"""HDF5 storage of height fields, QC maps and wave statistics."""

from __future__ import annotations

import os
import sys
import time
from contextlib import suppress
from pathlib import Path

import h5py
import numpy as np

from openfcd import __version__

_IS_WINDOWS = sys.platform.startswith("win")
_ATOMIC_REPLACE_RETRIES = 3
_ATOMIC_REPLACE_DELAY_S = 0.050

FORMAT_VERSION = 0

_MEDIAN_BLOCK_BYTES = 128 * 1024**2


class HDF5ResultStore:
    """Result file of a run, organized as ``batches/<batch>/...``.

    In mode ``"w"`` data goes to ``<path>.tmp``. :meth:`close` renames it over
    ``path``; :meth:`discard`, or leaving a ``with`` block through an exception,
    removes it and keeps the previous file. Height fields are (H, W) arrays in mm.
    """

    def __init__(
        self,
        path: str | Path,
        mode: str = "r",
        *,
        compression: str | None = None,
        compression_level: int = 1,
        storage_dtype: str = "float64",
    ):
        self._path = Path(path)
        self._mode = mode
        if compression not in (None, "gzip"):
            raise ValueError("HDF5 compression must be None or 'gzip'")
        self._compression = compression
        self._compression_level = max(0, min(9, int(compression_level)))
        if storage_dtype not in {"float64", "float32"}:
            raise ValueError("HDF5 storage dtype must be 'float64' or 'float32'")
        self._storage_dtype = np.dtype(storage_dtype)
        self._file: h5py.File | None = None
        self._tmp_path: Path | None = None

    @classmethod
    def open(
        cls,
        path: str | Path,
        mode: str = "r",
        *,
        compression: str | None = None,
        compression_level: int = 1,
        storage_dtype: str = "float64",
    ) -> HDF5ResultStore:
        store = cls(
            path,
            mode,
            compression=compression,
            compression_level=compression_level,
            storage_dtype=storage_dtype,
        )
        if mode == "w":
            store._tmp_path = Path(str(path) + ".tmp")
            _require_unused(store._tmp_path)
            store._file = h5py.File(store._tmp_path, "w")
            store._file.attrs["format_version"] = FORMAT_VERSION
            store._file.attrs["openfcd_version"] = __version__
            store._file.attrs["result_storage_compression"] = compression or "none"
            store._file.attrs["result_storage_compression_level"] = (
                store._compression_level if compression else 0
            )
            store._file.attrs["result_storage_dtype"] = store._storage_dtype.name
        else:
            store._tmp_path = None
            store._file = h5py.File(path, mode)
        return store

    @classmethod
    def open_existing_for_append(cls, h5_path: str | Path) -> HDF5ResultStore:
        """Open an existing file to add groups and datasets.

        Storage settings are taken from the file. :meth:`close` only closes the
        handle; a caller working on a temporary copy renames it itself.
        """
        source = h5py.File(Path(h5_path), "a")
        stored_compression = source.attrs.get("result_storage_compression", "none")
        stored_level = source.attrs.get("result_storage_compression_level", 0)
        stored_dtype = str(source.attrs.get("result_storage_dtype", "float64"))
        compression = "gzip" if stored_compression == "gzip" else None
        store = cls(
            h5_path,
            "append",
            compression=compression,
            compression_level=int(stored_level) if compression else 1,
            storage_dtype=stored_dtype,
        )
        store._tmp_path = None
        store._file = source
        return store

    def _dataset_kwargs(self) -> dict:
        if self._compression is None:
            return {}
        return {
            "compression": self._compression,
            "compression_opts": self._compression_level,
            "shuffle": True,
        }

    def _storage_array(self, value: np.ndarray) -> np.ndarray:
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.floating):
            return array.astype(self._storage_dtype, copy=False)
        return array

    def list_batches(self) -> list[str]:
        grp = self._file.get("batches", None)
        if grp is None:
            return []
        return list(grp.keys())

    def write_file_attrs(self, attrs: dict) -> None:
        """Set attributes on the root of the file."""
        if self._file is None:
            raise RuntimeError("result store is closed")
        for key, value in attrs.items():
            self._file.attrs[key] = value

    def read_batch_meta(self, batch: str) -> dict:
        grp = self._file[f"batches/{batch}"]
        return dict(grp.attrs)

    def read_summary(self, batch: str, kind: str) -> np.ndarray:
        """Return a summary field such as ``eta_mean`` or ``eta_rms``."""
        return self._file[f"batches/{batch}/{kind}"][:]

    def list_frames(self, batch: str) -> list[int]:
        grp = self._file.get(f"batches/{batch}/frames", None)
        if grp is None:
            return []
        return sorted(int(k) for k in grp.keys())

    def read_frame(self, batch: str, frame_id: int) -> np.ndarray:
        return self._file[f"batches/{batch}/frames/{frame_id}"][:]

    def read_frame_attrs(self, batch: str, frame_id: int) -> dict:
        return dict(self._file[f"batches/{batch}/frames/{frame_id}"].attrs)

    def read_stack(self, batch: str, frame_ids: list[int] | None = None) -> np.ndarray:
        """Return ``eta_stack`` (N, H, W).

        ``frame_ids`` are positions along the first axis, in increasing order.
        """
        ds = self._file[f"batches/{batch}/eta_stack"]
        if frame_ids is None:
            return ds[:]
        return ds[frame_ids]

    def batch_status(self, batch: str) -> dict:
        grp = self._file.get(f"batches/{batch}", None)
        if grp is None:
            return {"total": 0, "done": 0, "error": 0, "skipped": 0}
        frames = grp.get("frames", None)
        if frames is None:
            return {"total": 0, "done": 0, "error": 0, "skipped": 0}
        total = len(frames)
        done = sum(1 for k in frames if frames[k].attrs.get("status") == "ok")
        error = sum(1 for k in frames if frames[k].attrs.get("status") == "error")
        skipped = sum(1 for k in frames if frames[k].attrs.get("status") == "skipped")
        return {"total": total, "done": done, "error": error, "skipped": skipped}

    def frame_median(self, batch: str, shape: tuple[int, int]) -> np.ndarray:
        """Return the per-pixel median of the frames of the given shape.

        Non-finite samples are ignored. The frames are read in blocks of pixels,
        so memory use stays bounded for long sequences.
        """
        group = self._file[f"batches/{batch}/frames"]
        names = [name for name in group if group[name].shape == shape]
        median = np.full(shape, np.nan)
        if not names:
            return median
        height, width = shape
        dtype, chunks = group[names[0]].dtype, group[names[0]].chunks
        block_pixels = max(1, _MEDIAN_BLOCK_BYTES // (len(names) * dtype.itemsize))
        # Blocks are whole chunks unless the chunks of all frames together exceed
        # the limit: each partial read decompresses its chunk again.
        rows, cols = chunks or (1, width)
        cols = min(width, cols * max(1, block_pixels // (rows * cols)))
        rows = min(height, rows * (block_pixels // (rows * cols)) or max(1, block_pixels // cols))
        buffer = np.empty((len(names), rows, cols), dtype=dtype)
        for top in range(0, height, rows):
            for left in range(0, width, cols):
                block = np.s_[top : top + rows, left : left + cols]
                target = median[block]
                samples = buffer[:, : target.shape[0], : target.shape[1]]
                for sample, name in zip(samples, names, strict=True):
                    # Datasets are not kept open: each holds its own chunk cache.
                    sample[...] = group[name][block]
                target[...] = _finite_median(samples)
        return median

    def write_batch(self, batch: str, data: dict, meta: dict) -> None:
        """Write batch attributes from ``meta`` and height fields from ``data``.

        ``data`` may hold ``eta_mean``, ``eta_median`` and ``eta_rms`` (H, W) and
        ``eta_stack`` (N, H, W). Existing datasets of the same name are replaced.
        """
        grp = self._file.require_group(f"batches/{batch}")
        for k, v in meta.items():
            grp.attrs[k] = v
        for key in ("eta_mean", "eta_median", "eta_rms"):
            if key in data:
                arr = self._storage_array(data[key])
                if key in grp:
                    del grp[key]
                grp.create_dataset(key, data=arr, **self._dataset_kwargs())
        if "eta_stack" in data:
            stack = self._storage_array(data["eta_stack"])
            if "eta_stack" in grp:
                del grp["eta_stack"]
            n, h, w = stack.shape
            grp.create_dataset("eta_stack", data=stack, chunks=(1, h, w), **self._dataset_kwargs())

    def read_frame_qc(self, batch: str, frame_id: int, name: str) -> np.ndarray:
        return self._file[f"batches/{batch}/qc/{frame_id}/{name}"][:]

    def list_frame_qc(self, batch: str, frame_id: int) -> list[str]:
        grp = self._file.get(f"batches/{batch}/qc/{frame_id}", None)
        if grp is None:
            return []
        return sorted(grp.keys())

    def write_frame(
        self,
        batch: str,
        frame_id: int,
        eta: np.ndarray,
        attrs: dict,
        *,
        qc_datasets: dict[str, np.ndarray] | None = None,
    ) -> None:
        """Write one height field, replacing any previous frame and its QC maps.

        Missing ``eta_mean_mm`` and ``eta_rms_mm`` attributes are computed from
        the finite pixels.
        """
        grp = self._file.require_group(f"batches/{batch}/frames")
        if str(frame_id) in grp:
            del grp[str(frame_id)]
        eta_array = np.asarray(eta)
        ds = grp.create_dataset(
            str(frame_id),
            data=self._storage_array(eta_array),
            **self._dataset_kwargs(),
        )
        if "eta_mean_mm" not in attrs or "eta_rms_mm" not in attrs:
            attrs = dict(attrs)
            finite = np.isfinite(eta_array)
            if "eta_mean_mm" not in attrs:
                attrs["eta_mean_mm"] = (
                    float(np.nanmean(eta_array[finite])) if finite.any() else np.nan
                )
            if "eta_rms_mm" not in attrs:
                attrs["eta_rms_mm"] = (
                    float(np.sqrt(np.nanmean(eta_array[finite] ** 2))) if finite.any() else np.nan
                )
        for k, v in attrs.items():
            ds.attrs[k] = v
        qc_root = self._file.require_group(f"batches/{batch}/qc")
        if str(frame_id) in qc_root:
            del qc_root[str(frame_id)]
        if qc_datasets is not None:
            qc_grp = qc_root.create_group(str(frame_id))
            for name, arr in qc_datasets.items():
                qc_grp.create_dataset(name, data=self._storage_array(arr), **self._dataset_kwargs())

    def write_wave_stats_per_frame(
        self,
        batch: str,
        per_frame_payloads: dict[int, dict],
        attrs: dict,
    ) -> None:
        """Write per-frame wave statistics into ``batches/{batch}/wave_stats/``.

        Layout::

            batches/{batch}/wave_stats/
              attrs: <attrs dict, sorted-key order>
              frame_{fid}/
                attrs: frame_id, n_segments, segments_meta
                segments/{idx:04d}/
                  attrs: s_lo_mm, s_hi_mm, label, color, visible (uint8)
                  wavelength_mm     scalar float64
                  wavenumber_per_mm scalar float64
                  S_gamma_N_per_m   scalar float64
                  S_g_N_per_m       scalar float64
                  S_cg_N_per_m      scalar float64
                  peaks   (n, 2) float64, columns (s_mm, eta_mm)
                  troughs (n, 2) float64, columns (s_mm, eta_mm)
                  heights (n,)   float64

        Existing groups of frames not in ``per_frame_payloads`` are left as they are.
        """
        ws_grp = self._file.require_group(f"batches/{batch}/wave_stats")
        for k in sorted(attrs.keys()):
            ws_grp.attrs[k] = attrs[k]

        for fid in sorted(per_frame_payloads.keys()):
            payload = per_frame_payloads[fid]
            frame_key = f"frame_{fid}"
            if frame_key in ws_grp:
                del ws_grp[frame_key]
            frame_grp = ws_grp.create_group(frame_key)

            seg_payloads = payload["segments"]
            frame_attrs = {
                "frame_id": int(fid),
                "n_segments": int(len(seg_payloads)),
                "segments_meta": str(payload["segments_meta_json"]),
            }
            for k in sorted(frame_attrs.keys()):
                frame_grp.attrs[k] = frame_attrs[k]

            segs_grp = frame_grp.create_group("segments")
            sorted_segs = sorted(seg_payloads, key=lambda d: int(d["segment_idx"]))
            for seg in sorted_segs:
                idx = int(seg["segment_idx"])
                seg_grp = segs_grp.create_group(f"{idx:04d}")
                seg_attrs = {
                    "s_lo_mm": float(seg["s_lo_mm"]),
                    "s_hi_mm": float(seg["s_hi_mm"]),
                    "label": str(seg.get("label", "")),
                    "color": str(seg.get("color", "#1f77b4")),
                    "visible": np.uint8(1 if bool(seg.get("visible", True)) else 0),
                }
                for k in sorted(seg_attrs.keys()):
                    seg_grp.attrs[k] = seg_attrs[k]
                seg_grp.create_dataset(
                    "wavelength_mm",
                    data=np.float64(seg["wavelength_mm"]),
                )
                seg_grp.create_dataset(
                    "wavenumber_per_mm",
                    data=np.float64(seg["wavenumber_per_mm"]),
                )
                seg_grp.create_dataset(
                    "S_gamma_N_per_m",
                    data=np.float64(seg.get("S_gamma_N_per_m", float("nan"))),
                )
                seg_grp.create_dataset(
                    "S_g_N_per_m",
                    data=np.float64(seg.get("S_g_N_per_m", float("nan"))),
                )
                seg_grp.create_dataset(
                    "S_cg_N_per_m",
                    data=np.float64(seg.get("S_cg_N_per_m", float("nan"))),
                )
                seg_grp.create_dataset(
                    "peaks",
                    data=np.asarray(seg["peaks"], dtype=np.float64),
                )
                seg_grp.create_dataset(
                    "troughs",
                    data=np.asarray(seg["troughs"], dtype=np.float64),
                )
                seg_grp.create_dataset(
                    "heights",
                    data=np.asarray(seg["heights"], dtype=np.float64),
                )

        self._file.flush()

    def close(self) -> None:
        """Close the file and, in mode ``"w"``, put it in place."""
        if self._file is None:
            return
        self._file.close()
        self._file = None
        if self._tmp_path is not None:
            atomic_replace(self._tmp_path, self._path)

    def discard(self) -> None:
        """Close the file and, in mode ``"w"``, drop the data written so far."""
        if self._file is None:
            return
        # Closing can fail for the reason that made the caller give up, for
        # instance a full disk; the temporary file must go all the same.
        with suppress(OSError, RuntimeError, ValueError):
            self._file.close()
        self._file = None
        if self._tmp_path is not None:
            self._tmp_path.unlink(missing_ok=True)

    def __enter__(self) -> HDF5ResultStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.discard()


def _require_unused(tmp_path: Path) -> None:
    """Raise if another process is writing ``tmp_path``.

    Creating a file truncates it before HDF5 checks the lock, which would destroy
    the data of the other process.
    """
    if not tmp_path.exists():
        return
    try:
        h5py.File(tmp_path, "r+").close()
    except OSError as exc:
        # The exception type for a locked file depends on the platform.
        if "unable to lock file" in str(exc):
            raise RuntimeError(f"Another process is writing {tmp_path.with_suffix('')}") from exc
        # Any other error: a file left behind by an interrupted run.


def _finite_median(samples: np.ndarray) -> np.ndarray:
    """Return the median over the first axis, ignoring non-finite samples.

    Unlike ``np.nanmedian`` this stays fast for long axes and accepts pixels
    without any finite sample, which give NaN. ``samples`` is modified.
    """
    samples[~np.isfinite(samples)] = np.nan
    samples.sort(axis=0)  # NaN sorts last
    count = np.count_nonzero(~np.isnan(samples), axis=0)[None]
    low = np.take_along_axis(samples, np.maximum(count - 1, 0) // 2, axis=0)
    high = np.take_along_axis(samples, np.minimum(count // 2, len(samples) - 1), axis=0)
    return (low[0].astype(np.float64) + high[0]) / 2


# File-level primitives. Error handling and cleanup belong to the callers.


def copy_skipping_wave_stats(src_path: Path, dst_path: Path) -> None:
    """Copy an HDF5 result file, omitting ``batches/*/wave_stats``.

    Traversal is in sorted order for deterministic output. A partial
    ``dst_path`` is left in place on failure.
    """
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for k in sorted(src.attrs.keys()):
            dst.attrs[k] = src.attrs[k]

        for top_key in sorted(src.keys()):
            if top_key != "batches":
                src.copy(top_key, dst)
                continue

            dst_batches = dst.create_group("batches")
            for k in sorted(src["batches"].attrs.keys()):
                dst_batches.attrs[k] = src["batches"].attrs[k]

            for batch_name in sorted(src["batches"].keys()):
                src_b = src["batches"][batch_name]
                dst_b = dst_batches.create_group(batch_name)
                for k in sorted(src_b.attrs.keys()):
                    dst_b.attrs[k] = src_b.attrs[k]
                for sub_name in sorted(src_b.keys()):
                    if sub_name == "wave_stats":
                        continue  # the caller recomputes it
                    src_b.copy(sub_name, dst_b)


def write_qc_summary_into(h5: h5py.File, summary: dict) -> None:
    """Write a QC noise summary into an open file.

    Dict values become groups holding their entries as attributes; other values
    become file attributes. Keys keep insertion order, not sorted order, so the
    file layout stays stable.
    """
    for key, val in summary.items():
        if isinstance(val, dict):
            grp = h5.create_group(key)
            for sub_key, sub_val in val.items():
                grp.attrs[sub_key] = sub_val
        else:
            h5.attrs[key] = val


def atomic_replace(tmp: Path, target: Path) -> None:
    """Atomically rename ``tmp`` over ``target``.

    On Windows, retries briefly because HDF5 or antivirus handles can hold a
    transient lock. ``tmp`` is left in place on failure.
    """
    if not _IS_WINDOWS:
        os.replace(tmp, target)
        return

    last_err: PermissionError | None = None
    for attempt in range(_ATOMIC_REPLACE_RETRIES):
        try:
            os.replace(tmp, target)
            return
        except PermissionError as err:
            last_err = err
            if attempt == _ATOMIC_REPLACE_RETRIES - 1:
                break
            time.sleep(_ATOMIC_REPLACE_DELAY_S)
    assert last_err is not None
    raise last_err
