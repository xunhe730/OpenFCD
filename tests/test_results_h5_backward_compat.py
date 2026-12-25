"""Backward compatibility of ``results.h5`` after a wave-stats recompute.

An older reader must still be able to open and read every field it knows about:

- No new required file or group attributes, schema bump or renamed key.
- No existing dataset changes dtype or shape.
- The ``wave_stats/`` subtree schema version stays at 3.

The "old reader" is simulated by accessing exactly that field set and asserting
the expected dtypes.
"""

from __future__ import annotations

import h5py
import numpy as np

from openfcd.io.annotation import (
    AnnotationSchema,
    ProfileLineData,
    WaveSegment,
    WaveStatsConfig,
)
from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.wave_stats_pipeline import (
    compute_and_write_wave_stats,
    recompute_into_existing_run,
)

H, W = 60, 200
PX_PER_MM = 10.0
LAMBDA_MM = 10.0
L_MM = (W - 1) / PX_PER_MM
BATCH = "default"


def _make_eta(shift: float = 0.0) -> np.ndarray:
    cols = np.arange(W, dtype=np.float64)
    s_mm = cols / PX_PER_MM
    eta_row = np.exp(-0.03 * s_mm) * np.sin(2.0 * np.pi * (s_mm - shift) / LAMBDA_MM)
    return np.tile(eta_row, (H, 1))


def _make_annotation() -> AnnotationSchema:
    half = L_MM / 2.0
    segs = [
        WaveSegment(s_lo_mm=-half, s_hi_mm=0.0, label="fore"),
        WaveSegment(s_lo_mm=0.0, s_hi_mm=half, label="aft"),
    ]
    ws = WaveStatsConfig(
        segments_by_frame={"0": list(segs), "1": list(segs)},
        peak_prominence_k=0.15,
    )
    pl = ProfileLineData(start=(H / 2.0, 0.0), end=(H / 2.0, float(W - 1)))
    return AnnotationSchema(wave_stats=ws, profile_line=pl)


def _build_h5(path) -> None:
    store = HDF5ResultStore.open(path, "w")
    store.write_frame(BATCH, 0, _make_eta(0.0), {"status": "ok"})
    store.write_frame(BATCH, 1, _make_eta(0.1), {"status": "ok"})
    store.write_batch(
        BATCH,
        data={"eta_mean": np.zeros((H, W))},
        meta={"pixel_per_mm_median": PX_PER_MM},
    )
    compute_and_write_wave_stats(
        annotation=_make_annotation(),
        store=store,
        batches=[BATCH],
        px_per_mm_by_batch={BATCH: PX_PER_MM},
        eta_loader=lambda b, fid: store.read_frame(b, int(fid)),
    )
    store.close()


# "Old reader" surface — fields an older reader knows

_FILE_ATTRS = {
    "format_version": np.integer,
    "openfcd_version": (str, bytes),
}

_BATCH_ATTRS = {
    "pixel_per_mm_median": np.floating,
}

_FRAME_ATTRS = {
    "status": (str, bytes),
}

_WAVE_STATS_ATTRS = {
    "schema_version": np.integer,
    "prominence_k": np.floating,
    "ds_mm": np.floating,
    "n_frames": np.integer,
}

_PER_FRAME_SEG_DATASETS = {
    "wavelength_mm": (np.floating, ()),
    "wavenumber_per_mm": (np.floating, ()),
    "S_gamma_N_per_m": (np.floating, ()),
    "S_g_N_per_m": (np.floating, ()),
    "S_cg_N_per_m": (np.floating, ()),
    # peaks/troughs/heights: variable last-dim, only dtype enforced
    "peaks": (np.floating, None),
    "troughs": (np.floating, None),
    "heights": (np.floating, None),
}


def _isinstance_value(value, expected) -> bool:
    if isinstance(expected, tuple) and all(isinstance(e, type) for e in expected):
        # plain Python type tuple (str, bytes)
        return isinstance(value, expected)
    if isinstance(expected, type):
        return isinstance(value, expected)
    return np.issubdtype(np.asarray(value).dtype, expected)


def _simulated_old_reader(h5_path) -> None:
    """Touch every field of the old reader; any missing key / wrong dtype raises."""
    with h5py.File(h5_path, "r") as f:
        for key, expected in _FILE_ATTRS.items():
            assert key in f.attrs, f"file attr missing: {key}"
            assert _isinstance_value(f.attrs[key], expected), f"file attr {key} dtype changed"

        assert "batches" in f
        for bname in f["batches"]:
            b = f["batches"][bname]
            for key, expected in _BATCH_ATTRS.items():
                assert key in b.attrs, f"batch attr missing: {bname}/{key}"
                assert _isinstance_value(b.attrs[key], expected)

            # frames
            for fid in b.get("frames", {}):
                ds = b["frames"][fid]
                assert np.issubdtype(ds.dtype, np.floating)
                for key, expected in _FRAME_ATTRS.items():
                    assert key in ds.attrs
                    assert _isinstance_value(ds.attrs[key], expected)

            # eta_mean (if present)
            if "eta_mean" in b:
                assert np.issubdtype(b["eta_mean"].dtype, np.floating)
                assert b["eta_mean"].shape == (H, W)

            # wave_stats subtree
            ws = b.get("wave_stats")
            if ws is None:
                continue
            for key, expected in _WAVE_STATS_ATTRS.items():
                assert key in ws.attrs, f"wave_stats attr missing: {key}"
                assert _isinstance_value(ws.attrs[key], expected)
            assert int(ws.attrs["schema_version"]) == 3, (
                "schema_version bumped — would break revert"
            )

            for fname in ws:
                if not fname.startswith("frame_"):
                    continue
                frame_grp = ws[fname]
                for seg_key in frame_grp.get("segments", {}):
                    seg = frame_grp["segments"][seg_key]
                    for dsname, (exp_dtype, exp_shape) in _PER_FRAME_SEG_DATASETS.items():
                        assert dsname in seg, f"seg dataset missing: {dsname}"
                        ds = seg[dsname]
                        assert np.issubdtype(ds.dtype, exp_dtype)
                        if exp_shape is not None:
                            assert ds.shape == exp_shape


# Tests


def test_fresh_build_passes_old_reader(tmp_path):
    p = tmp_path / "results.h5"
    _build_h5(p)
    _simulated_old_reader(p)


def test_after_recompute_passes_old_reader(tmp_path):
    p = tmp_path / "results.h5"
    _build_h5(p)
    ok = recompute_into_existing_run(p, _make_annotation())
    assert ok is True
    _simulated_old_reader(p)


def test_recompute_preserves_existing_dataset_dtypes(tmp_path):
    """The non-wave_stats datasets / attrs must survive recompute byte-for-byte
    in their original dtype/shape (no silent upcast or widening)."""
    p = tmp_path / "results.h5"
    _build_h5(p)

    with h5py.File(p, "r") as f:
        frame0_dtype = f[f"batches/{BATCH}/frames/0"].dtype
        frame0_shape = f[f"batches/{BATCH}/frames/0"].shape
        eta_mean_dtype = f[f"batches/{BATCH}/eta_mean"].dtype
        eta_mean_shape = f[f"batches/{BATCH}/eta_mean"].shape

    recompute_into_existing_run(p, _make_annotation())

    with h5py.File(p, "r") as f:
        assert f[f"batches/{BATCH}/frames/0"].dtype == frame0_dtype
        assert f[f"batches/{BATCH}/frames/0"].shape == frame0_shape
        assert f[f"batches/{BATCH}/eta_mean"].dtype == eta_mean_dtype
        assert f[f"batches/{BATCH}/eta_mean"].shape == eta_mean_shape
