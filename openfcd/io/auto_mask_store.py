"""On-disk storage of automatic mask runs.

Each run under ``annotations/auto_mask/runs/<run_id>/`` holds ``masks.h5``,
``manifest.json`` and ``qc.json``. Beside ``runs/``, ``active.json`` names the
accepted run and ``workflow.json`` holds the state of the masking workflow.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numpy as np

SCHEMA_VERSION = 1
Visibility = Literal["present", "partial", "absent", "skipped"]

_VISIBILITIES = frozenset({"present", "partial", "absent", "skipped"})
_ACTIVATABLE_STATUS = "ready_to_accept"
_RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_UTF8 = h5py.string_dtype(encoding="utf-8")


@dataclass(frozen=True)
class MaskFrame:
    """One frame of a run; ``robot_mask`` is a boolean (H, W) body mask.

    ``source`` is ``manual_anchor``, ``manual_override`` or the name of the
    backend that produced the mask.
    """

    frame_name: str
    robot_mask: np.ndarray
    visibility: Visibility
    source: str
    confidence: float
    accepted: bool


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _validate_run_id(run_id: str) -> str:
    if not _RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id must start with an alphanumeric character and contain only "
            "alphanumeric characters, '.', '_' or '-'"
        )
    return run_id


def _validate_shape(image_shape: Sequence[int]) -> tuple[int, int]:
    if len(image_shape) != 2:
        raise ValueError("image_shape must be a two-dimensional (height, width) shape")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError("image_shape dimensions must be positive")
    return height, width


class AutoMaskStore:
    """Store automatic mask runs of one project.

    A run goes from ``incomplete`` to ``ready_to_accept``, optionally through
    ``candidate`` while it awaits review, and then to ``accepted``.
    """

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self.root = self.project_dir / "annotations" / "auto_mask"
        self.runs_dir = self.root / "runs"
        self.workflow_path = self.root / "workflow.json"
        self.active_path = self.root / "active.json"

    def initialize_workflow(self, workflow: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Save and return an idle workflow state updated with ``workflow``."""
        payload = {
            "schema_version": SCHEMA_VERSION,
            "status": "idle",
            "candidate_run_id": None,
            "updated_at": _utc_now(),
        }
        if workflow is not None:
            payload.update(dict(workflow))
            payload["schema_version"] = SCHEMA_VERSION
            payload["updated_at"] = _utc_now()
        self.save_workflow(payload)
        return payload

    def save_workflow(self, workflow: Mapping[str, Any]) -> None:
        payload = dict(workflow)
        payload["schema_version"] = SCHEMA_VERSION
        payload["updated_at"] = _utc_now()
        _atomic_write_json(self.workflow_path, payload)

    def load_workflow(self) -> dict[str, Any] | None:
        if not self.workflow_path.exists():
            return None
        return _read_json(self.workflow_path)

    def create_run(
        self,
        run_id: str,
        frame_names: Sequence[str],
        image_shape: Sequence[int],
        *,
        manifest: Mapping[str, Any] | None = None,
    ) -> Path:
        """Create an empty, incomplete run and return its directory.

        ``image_shape`` is (H, W). ``manifest`` adds fields to ``manifest.json``
        and must not override the built-in ones.
        """
        run_id = _validate_run_id(run_id)
        height, width = _validate_shape(image_shape)
        names = [str(name) for name in frame_names]
        if not names or any(not name for name in names):
            raise ValueError("frame_names must contain at least one non-empty frame name")
        if len(set(names)) != len(names):
            raise ValueError("frame_names must be unique")

        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        h5_path = run_dir / "masks.h5"
        h5_tmp = run_dir / "masks.h5.tmp"
        try:
            count = len(names)
            with h5py.File(h5_tmp, "w") as handle:
                handle.attrs["schema_version"] = SCHEMA_VERSION
                handle.attrs["run_id"] = run_id
                handle.attrs["image_height"] = height
                handle.attrs["image_width"] = width
                handle.create_dataset(
                    "robot_mask",
                    shape=(count, height, width),
                    dtype=np.bool_,
                    chunks=(1, height, width),
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                )
                handle.create_dataset(
                    "frame_name", data=np.asarray(names, dtype=object), dtype=_UTF8
                )
                handle.create_dataset(
                    "visibility",
                    data=np.asarray(["present"] * count, dtype=object),
                    dtype=_UTF8,
                )
                handle.create_dataset(
                    "source",
                    data=np.asarray([""] * count, dtype=object),
                    dtype=_UTF8,
                )
                handle.create_dataset(
                    "confidence",
                    data=np.full(count, np.nan, dtype=np.float32),
                )
                handle.create_dataset("accepted", data=np.zeros(count, dtype=np.bool_))
                handle.create_dataset("_written", data=np.zeros(count, dtype=np.bool_))
                handle.flush()
            os.replace(h5_tmp, h5_path)

            payload: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "status": "incomplete",
                "created_at": _utc_now(),
                "updated_at": _utc_now(),
                "frame_count": len(names),
                "frame_names": names,
                "image_shape": [height, width],
            }
            if manifest is not None:
                reserved = set(payload)
                overlap = reserved.intersection(manifest)
                if overlap:
                    raise ValueError(f"manifest cannot override reserved fields: {sorted(overlap)}")
                payload.update(dict(manifest))
            _atomic_write_json(run_dir / "manifest.json", payload)
            _atomic_write_json(
                run_dir / "qc.json",
                {"schema_version": SCHEMA_VERSION, "status": "pending", "frames": []},
            )
        except BaseException:
            h5_tmp.unlink(missing_ok=True)
            for child in run_dir.iterdir():
                child.unlink(missing_ok=True)
            run_dir.rmdir()
            raise
        return run_dir

    def write_frame(
        self,
        run_id: str,
        frame_name: str,
        robot_mask: np.ndarray,
        *,
        visibility: Visibility,
        source: str,
        confidence: float,
        accepted: bool = False,
    ) -> None:
        """Store the mask and metadata of one frame.

        ``confidence`` lies in [0, 1]. ``absent`` and ``skipped`` frames require
        an empty mask.
        """
        if visibility not in _VISIBILITIES:
            raise ValueError(f"Unsupported visibility: {visibility}")
        if not source:
            raise ValueError("source must not be empty")
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be finite and between 0 and 1")

        manifest = self.load_manifest(run_id)
        if manifest["status"] not in {"incomplete", "candidate"}:
            raise RuntimeError(f"Run {run_id} is not writable: {manifest['status']}")
        expected_shape = tuple(int(value) for value in manifest["image_shape"])
        mask = np.asarray(robot_mask, dtype=np.bool_)
        if mask.shape != expected_shape:
            raise ValueError(
                f"Mask shape {mask.shape} does not match run image shape {expected_shape}"
            )
        if visibility in {"absent", "skipped"} and bool(np.any(mask)):
            raise ValueError(f"{visibility} frames must have an empty body mask")

        with h5py.File(self._h5_path(run_id), "r+") as handle:
            index = self._frame_index(handle, frame_name)
            handle["robot_mask"][index] = mask
            handle["visibility"][index] = visibility
            handle["source"][index] = source
            handle["confidence"][index] = confidence
            handle["accepted"][index] = bool(accepted)
            handle["_written"][index] = True
            handle.flush()

    def read_frame(
        self,
        run_id: str,
        frame_name: str,
        *,
        expected_shape: Sequence[int] | None = None,
    ) -> MaskFrame:
        """Return a written frame, checking its shape against ``expected_shape``."""
        with h5py.File(self._h5_path(run_id), "r") as handle:
            index = self._frame_index(handle, frame_name)
            if not bool(handle["_written"][index]):
                raise RuntimeError(f"Frame {frame_name} has not been written in run {run_id}")
            stored_shape = (
                int(handle.attrs["image_height"]),
                int(handle.attrs["image_width"]),
            )
            if expected_shape is not None and _validate_shape(expected_shape) != stored_shape:
                raise ValueError(
                    f"Requested image shape {tuple(expected_shape)} does not match "
                    f"stored shape {stored_shape}"
                )
            mask = np.asarray(handle["robot_mask"][index], dtype=np.bool_)
            if mask.shape != stored_shape:
                raise ValueError(
                    f"Stored mask shape {mask.shape} does not match declared shape {stored_shape}"
                )
            visibility = cast(Visibility, handle["visibility"].asstr()[index])
            if visibility not in _VISIBILITIES:
                raise ValueError(f"Invalid frame metadata for {frame_name}")
            return MaskFrame(
                frame_name=frame_name,
                robot_mask=mask,
                visibility=visibility,
                source=handle["source"].asstr()[index],
                confidence=float(handle["confidence"][index]),
                accepted=bool(handle["accepted"][index]),
            )

    def finalize_run(
        self,
        run_id: str,
        qc: Mapping[str, Any],
        *,
        status: Literal["candidate", "ready_to_accept"] = "candidate",
    ) -> None:
        """Save the QC report and set the status of a fully written run."""
        manifest = self.load_manifest(run_id)
        if manifest["status"] not in {"incomplete", "candidate"}:
            raise RuntimeError(f"Run {run_id} cannot be finalized from {manifest['status']}")
        with h5py.File(self._h5_path(run_id), "r") as handle:
            missing = [
                name
                for name, written in zip(
                    handle["frame_name"].asstr()[:],
                    np.asarray(handle["_written"][:], dtype=np.bool_),
                    strict=True,
                )
                if not written
            ]
        if missing:
            raise RuntimeError(f"Run {run_id} has unwritten frames: {missing}")

        qc_payload = dict(qc)
        qc_payload["schema_version"] = SCHEMA_VERSION
        qc_payload["run_id"] = run_id
        qc_payload["updated_at"] = _utc_now()
        _atomic_write_json(self._run_dir(run_id) / "qc.json", qc_payload)
        manifest["status"] = status
        manifest["updated_at"] = _utc_now()
        _atomic_write_json(self._run_dir(run_id) / "manifest.json", manifest)

    def mark_ready_to_accept(self, run_id: str, qc: Mapping[str, Any]) -> None:
        self.finalize_run(run_id, qc, status=_ACTIVATABLE_STATUS)

    def revise_candidate_qc(self, run_id: str, qc: Mapping[str, Any]) -> None:
        """Replace the QC report of a ``candidate`` run; masks and status are kept."""
        manifest = self.load_manifest(run_id)
        if manifest.get("status") != "candidate":
            raise RuntimeError(f"Run {run_id} QC cannot be revised from {manifest.get('status')}")
        payload = dict(qc)
        payload["schema_version"] = SCHEMA_VERSION
        payload["run_id"] = run_id
        payload["updated_at"] = _utc_now()
        _atomic_write_json(self._run_dir(run_id) / "qc.json", payload)

    def activate_run(self, run_id: str) -> None:
        """Accept all frames of a run and make it the active one.

        The run must be ``ready_to_accept`` or already ``accepted``.
        """
        manifest = self.load_manifest(run_id)
        if manifest["status"] == "accepted":
            current = self.load_active()
            if current is not None and current.get("run_id") == run_id:
                return
        elif manifest["status"] != _ACTIVATABLE_STATUS:
            raise RuntimeError(f"Run {run_id} cannot be activated from status {manifest['status']}")

        with h5py.File(self._h5_path(run_id), "r+") as handle:
            if not bool(np.all(handle["_written"][:])):
                raise RuntimeError(f"Run {run_id} is incomplete")
            handle["accepted"][:] = True
            handle.flush()

        manifest["status"] = "accepted"
        manifest["accepted_at"] = _utc_now()
        manifest["updated_at"] = manifest["accepted_at"]
        _atomic_write_json(self._run_dir(run_id) / "manifest.json", manifest)
        _atomic_write_json(
            self.active_path,
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "activated_at": manifest["accepted_at"],
            },
        )

    def load_active(self) -> dict[str, Any] | None:
        if not self.active_path.exists():
            return None
        return _read_json(self.active_path)

    def load_manifest(self, run_id: str) -> dict[str, Any]:
        return _read_json(self._run_dir(run_id) / "manifest.json")

    def load_qc(self, run_id: str) -> dict[str, Any]:
        return _read_json(self._run_dir(run_id) / "qc.json")

    def _run_dir(self, run_id: str) -> Path:
        return self.runs_dir / _validate_run_id(run_id)

    def _h5_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "masks.h5"

    @staticmethod
    def _frame_index(handle: h5py.File, frame_name: str) -> int:
        names = list(handle["frame_name"].asstr()[:])
        try:
            return names.index(frame_name)
        except ValueError as exc:
            raise KeyError(f"Unknown frame: {frame_name}") from exc
