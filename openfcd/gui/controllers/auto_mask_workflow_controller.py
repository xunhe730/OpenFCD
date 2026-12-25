"""Stateful controller for the guided Auto Mask workflow.

The controller owns no widgets. It persists workflow state through
:class:`~openfcd.io.auto_mask_store.AutoMaskStore` and exposes Qt signals that
the main window uses to update the image tree, navigate frames and lock
conflicting compute operations.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from openfcd.gui.workers.auto_mask_worker import AutoMaskWorker
from openfcd.io.annotation import load as load_annotation
from openfcd.io.auto_mask_store import AutoMaskStore, Visibility
from openfcd.io.image import scan_frames
from openfcd.io.project import ProjectModel

_VISIBLE = frozenset({"present", "partial"})
_TERMINAL_VISIBILITY = frozenset({"absent", "skipped"})
_ALL_VISIBILITY = _VISIBLE | _TERMINAL_VISIBILITY
# Saved states of an inference that is running or did not finish.
_INTERRUPTED = frozenset({"inferring", "reinferring", "cancelling", "cancelled"})


def _inventory_digest(frame_paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in frame_paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        try:
            stat = path.stat()
        except OSError:
            continue
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b":")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def _base_suggestion_indices(frame_count: int, max_gap: int) -> list[int]:
    if frame_count <= 0:
        return []
    indices = list(range(0, frame_count, max_gap))
    if indices[-1] != frame_count - 1:
        indices.append(frame_count - 1)
    return indices


def _default_thumbnail_loader(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L").resize((96, 64)), dtype=np.float32)


def _normalized_frame_difference(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32)
    b = np.asarray(right, dtype=np.float32)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("thumbnail arrays must have the same non-empty shape")
    lo = float(min(np.nanmin(a), np.nanmin(b)))
    hi = float(max(np.nanmax(a), np.nanmax(b)))
    scale = max(hi - lo, 1.0)
    return float(np.nanmean(np.abs(a - b)) / scale)


def suggest_annotation_frames(
    frame_paths: Sequence[str | Path],
    *,
    max_gap: int = 500,
    sample_stride: int = 25,
    max_change_peaks: int = 8,
    min_peak_distance: int = 100,
    thumbnail_loader: Callable[[Path], np.ndarray] | None = None,
) -> list[str]:
    """Return the names of frames to annotate first, in sequence order.

    The first frame, the last frame and frames at most ``max_gap`` apart give
    temporal coverage. Up to ``max_change_peaks`` additional frames mark the
    largest thumbnail differences between samples ``sample_stride`` frames apart,
    which suggest appearance or motion transitions. These are kept at least
    ``min_peak_distance`` frames from every other suggestion.
    """

    paths = [Path(path) for path in frame_paths]
    if not paths:
        return []
    if max_gap <= 0 or sample_stride <= 0 or min_peak_distance <= 0:
        raise ValueError("suggestion intervals must be positive")
    if max_change_peaks < 0:
        raise ValueError("max_change_peaks cannot be negative")

    selected = set(_base_suggestion_indices(len(paths), max_gap))
    if max_change_peaks == 0 or len(paths) < 2:
        return [paths[index].name for index in sorted(selected)]

    loader = thumbnail_loader or _default_thumbnail_loader
    sampled = list(range(0, len(paths), sample_stride))
    if sampled[-1] != len(paths) - 1:
        sampled.append(len(paths) - 1)

    loaded: list[tuple[int, np.ndarray]] = []
    for index in sampled:
        try:
            loaded.append((index, loader(paths[index])))
        except (OSError, ValueError):
            continue

    scores: list[tuple[float, int]] = []
    for (left_index, left), (right_index, right) in zip(loaded, loaded[1:], strict=False):
        try:
            score = _normalized_frame_difference(left, right)
        except (ValueError, FloatingPointError):
            continue
        if math.isfinite(score):
            scores.append((score, right_index))

    peak_indices: list[int] = []
    for score, index in sorted(scores, reverse=True):
        if score <= 1e-6:
            break
        if any(abs(index - chosen) < min_peak_distance for chosen in peak_indices):
            continue
        if any(abs(index - chosen) < min_peak_distance for chosen in selected):
            continue
        peak_indices.append(index)
        selected.add(index)
        if len(peak_indices) >= max_change_peaks:
            break
    return [paths[index].name for index in sorted(selected)]


class AutoMaskWorkflowController(QObject):
    """Coordinate preparation, inference, review, cancellation, and acceptance."""

    workflow_changed = pyqtSignal(dict)
    frame_states_changed = pyqtSignal(dict)
    navigate_to_frame = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    progress_changed = pyqtSignal(int, str)
    busy_changed = pyqtSignal(bool)
    candidate_completed = pyqtSignal(dict)
    candidate_accepted = pyqtSignal(str)
    project_mask_mode_requested = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        worker_factory: Callable[..., Any] = AutoMaskWorker,
        store_factory: Callable[[Path], AutoMaskStore] = AutoMaskStore,
    ) -> None:
        super().__init__(parent)
        self._worker_factory = worker_factory
        self._store_factory = store_factory
        self._project_path: Path | None = None
        self._project_identity = ""
        self._store: AutoMaskStore | None = None
        self._workflow: dict[str, Any] = {}
        self._frame_paths: tuple[Path, ...] = ()
        self._disabled_indices: frozenset[int] = frozenset()
        self._current_frame: str | None = None
        self._worker: Any | None = None
        self._operation_token = ""
        self._stable_status = "idle"
        self._cancelling = False

    @property
    def project_path(self) -> Path | None:
        return self._project_path

    @property
    def workflow(self) -> dict[str, Any]:
        return dict(self._workflow)

    @property
    def frame_states(self) -> dict[str, dict[str, Any]]:
        states = self._workflow.get("frames", {})
        if not isinstance(states, dict):
            return {}
        return {
            str(name): dict(value) for name, value in states.items() if isinstance(value, Mapping)
        }

    @property
    def is_running(self) -> bool:
        return self._worker is not None

    @property
    def candidate_run_id(self) -> str | None:
        value = self._workflow.get("candidate_run_id")
        return str(value) if value else None

    def open_project(
        self,
        project_path: str | Path,
        *,
        frame_paths: Sequence[str | Path] | None = None,
        disabled_indices: Sequence[int] = (),
    ) -> dict[str, Any]:
        """Bind to a project and resume its persisted workflow, if present."""

        self.stop(wait_msec=1000)
        path = Path(project_path).resolve()
        self._project_path = path
        self._project_identity = str(path)
        self._store = self._store_factory(path)
        self._frame_paths = tuple(Path(value) for value in (frame_paths or ()))
        self._disabled_indices = frozenset(int(value) for value in disabled_indices)
        loaded = self._store.load_workflow()
        self._workflow = loaded or {
            "schema_version": 1,
            "status": "idle",
            "candidate_run_id": None,
            "frames": {},
            "anchors": {},
        }
        if self._workflow.get("status") in _INTERRUPTED:
            # Inference ended without a result, for example because the program was
            # killed; its run is incomplete. Continue from the annotation step.
            self._workflow["status"] = "annotating"
            self._workflow["candidate_run_id"] = self._workflow.get("accepted_run_id")
        self._stable_status = str(self._workflow.get("status", "idle"))
        self._apply_disabled_state(recompute_suggestions=False)
        self.busy_changed.emit(False)
        self._emit_state()
        return self.workflow

    def prepare(
        self,
        *,
        frame_paths: Sequence[str | Path] | None = None,
        include_change_peaks: bool = True,
        thumbnail_loader: Callable[[Path], np.ndarray] | None = None,
    ) -> list[str]:
        """Enter the annotation step and return the names of frames to annotate.

        Without ``frame_paths`` or previously set frames, the project's frame
        folder is scanned. Navigates to the first suggested frame.
        """

        self._require_project()
        if self.is_running:
            raise RuntimeError("Cannot prepare Auto Mask while inference is running")
        paths = tuple(Path(value) for value in (frame_paths or self._frame_paths))
        if not paths:
            project = ProjectModel.from_yaml(self._project_path / "project.yaml")
            frames_dir = Path(project.data.frames_dir)
            if not frames_dir.is_absolute():
                frames_dir = self._project_path / frames_dir
            paths = tuple(scan_frames(frames_dir, project.data.pattern))
        if not paths:
            raise ValueError("Auto Mask requires at least one input frame")
        self._frame_paths = paths
        enabled_paths = [
            path for index, path in enumerate(paths) if index not in self._disabled_indices
        ]
        if not enabled_paths:
            raise ValueError("Auto Mask requires at least one enabled input frame")
        suggested = suggest_annotation_frames(
            enabled_paths,
            max_change_peaks=8 if include_change_peaks else 0,
            thumbnail_loader=thumbnail_loader,
        )

        previous_frames = self.frame_states
        frames: dict[str, dict[str, Any]] = {}
        suggested_set = set(suggested)
        for index, path in enumerate(paths):
            state = dict(previous_frames.get(path.name, {}))
            state.setdefault("visibility", "present")
            state.setdefault("source", None)
            state["disabled"] = index in self._disabled_indices
            state["suggested"] = not state["disabled"] and path.name in suggested_set
            state["display_state"] = self._display_state(state)
            frames[path.name] = state

        frame_names = {path.name for path in paths}
        anchors = {
            name: spec
            for name, spec in self._normalized_anchors(self._workflow.get("anchors", {})).items()
            if name in frame_names
        }
        self._workflow.update(
            {
                "status": "annotating",
                "project_identity": self._project_identity,
                "frame_names": [path.name for path in paths],
                "frame_inventory_digest": _inventory_digest(paths),
                "suggested_frames": suggested,
                "disabled_frame_names": [
                    path.name for index, path in enumerate(paths) if index in self._disabled_indices
                ],
                "frames": frames,
                "anchors": anchors,
            }
        )
        self._stable_status = "annotating"
        self._save_and_emit()
        self.status_changed.emit(f"Auto Mask: annotate {len(suggested)} suggested frames")
        if suggested:
            self.navigate_to_frame.emit(suggested[0])
        return suggested

    def set_disabled_indices(self, indices: Sequence[int]) -> None:
        """Set the frames excluded from computation, keeping their visibility labels."""
        self._disabled_indices = frozenset(int(value) for value in indices)
        if not self._workflow:
            return
        status = str(self._workflow.get("status", "idle"))
        recompute = self.candidate_run_id is None and status in {"annotating", "ready_to_infer"}
        self._apply_disabled_state(recompute_suggestions=recompute)
        self._save_and_emit()

    def _apply_disabled_state(self, *, recompute_suggestions: bool) -> None:
        states = self.frame_states
        disabled_names = {
            path.name
            for index, path in enumerate(self._frame_paths)
            if index in self._disabled_indices
        }
        suggested = [
            str(name)
            for name in self._workflow.get("suggested_frames", [])
            if str(name) not in disabled_names
        ]
        if recompute_suggestions:
            enabled_paths = [
                path
                for index, path in enumerate(self._frame_paths)
                if index not in self._disabled_indices
            ]
            suggested = suggest_annotation_frames(enabled_paths) if enabled_paths else []
        suggested_set = set(suggested)
        for name, state in states.items():
            state["disabled"] = name in disabled_names
            state["suggested"] = name in suggested_set and name not in disabled_names
            if state["disabled"] and not state.get("source"):
                state["display_state"] = "pending"
            elif str(self._workflow.get("status")) in {"annotating", "ready_to_infer"}:
                state["display_state"] = self._display_state(state)
        self._workflow["frames"] = states
        self._workflow["suggested_frames"] = suggested
        self._workflow["disabled_frame_names"] = sorted(disabled_names)
        if str(self._workflow.get("status")) in {"annotating", "ready_to_infer"}:
            anchors = self._normalized_anchors(self._workflow.get("anchors", {}))
            self._workflow["status"] = (
                "ready_to_infer" if self._is_ready_to_infer(states, anchors) else "annotating"
            )
            self._stable_status = str(self._workflow["status"])

    def set_current_frame(self, frame_name: str | None) -> None:
        self._current_frame = str(frame_name) if frame_name else None

    def mark_current(
        self,
        visibility: Visibility,
        *,
        manual_override: bool = False,
        polygon_available: bool | None = None,
    ) -> str:
        return self.mark_frame(
            self._require_current_frame(),
            visibility,
            manual_override=manual_override,
            polygon_available=polygon_available,
        )

    def mark_frame(
        self,
        frame_name: str,
        visibility: Visibility,
        *,
        manual_override: bool = False,
        polygon_available: bool | None = None,
    ) -> str:
        """Save the body visibility of a frame and whether it is a manual anchor.

        A present or partial frame requires a saved body polygon. Return the
        resulting display state.
        """

        self._require_project()
        if visibility not in _ALL_VISIBILITY:
            raise ValueError(f"Unsupported visibility: {visibility}")
        states = self.frame_states
        if frame_name not in states:
            raise KeyError(f"Unknown frame: {frame_name}")

        anchors = self._normalized_anchors(self._workflow.get("anchors", {}))
        state = dict(states[frame_name])
        if state.get("disabled"):
            raise ValueError(f"Disabled frame does not require Auto Mask annotation: {frame_name}")
        state["visibility"] = visibility
        if visibility in _VISIBLE:
            if polygon_available is None:
                polygon_available = self._has_body_polygon(frame_name)
            if not polygon_available:
                raise ValueError(f"{visibility} frame {frame_name} requires a saved body polygon")
            source = (
                "manual_override"
                if manual_override or self.candidate_run_id is not None
                else "manual_anchor"
            )
            state["source"] = source
            anchors[frame_name] = {"source": source, "visibility": visibility}
        else:
            state["source"] = None
            anchors.pop(frame_name, None)
        state["resolved"] = True
        state["display_state"] = self._display_state(state)
        states[frame_name] = state
        self._workflow["frames"] = states
        self._workflow["anchors"] = anchors
        self._workflow["status"] = (
            "ready_to_infer" if self._is_ready_to_infer(states, anchors) else "annotating"
        )
        self._stable_status = str(self._workflow["status"])
        self._save_and_emit()
        return str(state["display_state"])

    def next_required_frame(self, *, navigate: bool = True) -> str | None:
        """Return the first unresolved suggested frame, else the first to review.

        Emit ``navigate_to_frame`` for it unless ``navigate`` is False.
        """
        states = self.frame_states
        suggested = [str(name) for name in self._workflow.get("suggested_frames", [])]
        review = self._review_representative_frames()
        if not review:
            review = [
                name
                for name in self._workflow.get("frame_names", [])
                if not states.get(str(name), {}).get("disabled")
                and states.get(str(name), {}).get("display_state") in {"failed", "needs_review"}
            ]
        unresolved = [
            name
            for name in suggested
            if not states.get(name, {}).get("disabled")
            and not bool(states.get(name, {}).get("resolved"))
        ]
        target = next(iter(unresolved or review), None)
        if target is not None and navigate:
            self.navigate_to_frame.emit(target)
        return target

    def acknowledge_current_review_interval(self) -> tuple[int, int]:
        """Accept the review interval around the current frame without new inference.

        Intervals with hard failures are rejected. Return the interval as
        inclusive (start, end) frame indices.
        """
        store = self._require_store()
        run_id = self.candidate_run_id
        frame_name = self._require_current_frame()
        if not run_id or self._workflow.get("status") != "review_required":
            raise RuntimeError("There is no candidate review interval to acknowledge")
        qc = store.load_qc(run_id)
        names = [str(name) for name in self._workflow.get("frame_names", [])]
        if frame_name not in names:
            raise KeyError(f"Unknown frame: {frame_name}")
        frame_index = names.index(frame_name)
        interval = next(
            (
                item
                for item in qc.get("review_intervals", [])
                if int(item.get("start_index", -1)) <= frame_index <= int(item.get("end_index", -1))
            ),
            None,
        )
        if interval is None:
            raise RuntimeError(f"{frame_name} is not in a flagged review interval")
        if str(interval.get("severity", "review")) == "failure":
            raise RuntimeError("Hard-failure intervals must be corrected, not acknowledged")
        start = int(interval["start_index"])
        end = int(interval["end_index"])
        for record in qc.get("frames", []):
            name = str(record.get("frame", ""))
            if name not in names:
                continue
            index = names.index(name)
            if start <= index <= end and not bool(record.get("hard_failure")):
                record["operator_acknowledged"] = True
                record["needs_review"] = False
                record["status"] = "acknowledged"
        qc["review_intervals"] = [
            item for item in qc.get("review_intervals", []) if item is not interval
        ]
        qc["hard_failures"] = sum(
            bool(record.get("hard_failure")) for record in qc.get("frames", [])
        )
        qc["needs_review_count"] = sum(
            bool(record.get("needs_review")) for record in qc.get("frames", [])
        )
        qc["status"] = (
            "review_required"
            if qc["hard_failures"] or qc["needs_review_count"]
            else "ready_to_accept"
        )
        store.revise_candidate_qc(run_id, qc)
        self._apply_qc_to_frame_states(qc)
        self._workflow["review_interval_count"] = len(qc["review_intervals"])
        if qc["status"] == "ready_to_accept":
            store.mark_ready_to_accept(run_id, qc)
            self._workflow["status"] = "ready_to_accept"
        else:
            self._workflow["status"] = "review_required"
        self._stable_status = str(self._workflow["status"])
        self._save_and_emit()
        self.next_required_frame()
        return start, end

    def _review_representative_frames(self) -> list[str]:
        run_id = self.candidate_run_id
        if not run_id or self._store is None:
            return []
        try:
            qc = self._store.load_qc(run_id)
        except (OSError, ValueError):
            return []
        result: list[str] = []
        for interval in qc.get("review_intervals", []):
            representatives = interval.get("representative_frames", [])
            if representatives:
                result.append(str(representatives[0]))
        return result

    def start_candidate_inference(
        self,
        *,
        backend: str = "sam2",
        fit_mode: str = "edge",
        box_method: str = "min_area_rect",
        frame_range: tuple[int, int] | None = None,
        parent_run_id: str | None = None,
    ) -> Any:
        """Start a candidate run in a background worker and return the worker.

        Its signals are ignored once another project or operation takes over.
        """

        self._require_project()
        if self.is_running:
            raise RuntimeError("Auto Mask inference is already running")
        if self._workflow.get("status") not in {
            "ready_to_infer",
            "review_required",
            "ready_to_accept",
        }:
            raise RuntimeError("Complete the suggested annotations before inference")
        if not self._normalized_anchors(self._workflow.get("anchors", {})):
            raise RuntimeError("Auto Mask requires at least one present/partial anchor")

        token = uuid.uuid4().hex
        identity = self._project_identity
        worker = self._worker_factory(
            self._project_path,
            backend=backend,
            fit_mode=fit_mode,
            box_method=box_method,
            frame_range=frame_range,
            parent_run_id=parent_run_id,
        )
        self._worker = worker
        self._operation_token = token
        self._cancelling = False
        self._stable_status = str(self._workflow.get("status", "ready_to_infer"))
        self._workflow["status"] = "inferring"
        self._save_and_emit()
        self.busy_changed.emit(True)

        worker.auto_mask_progress.connect(
            lambda pct, label: self._on_progress(worker, token, identity, pct, label)
        )
        worker.auto_mask_done.connect(
            lambda summary: self._on_done(worker, token, identity, summary)
        )
        worker.auto_mask_failed.connect(
            lambda message: self._on_failed(worker, token, identity, message)
        )
        worker.finished.connect(lambda: self._on_finished(worker, token, identity))
        worker.start()
        return worker

    def current_reinference_range(self) -> tuple[int, int] | None:
        """Return the inclusive index range to re-infer around the current frame.

        The range extends to the nearest manual anchor or absent or skipped frame
        before and after the current one, or to the end of the sequence. Return
        None without a candidate run or a current frame.
        """
        if not self._current_frame or not self.candidate_run_id:
            return None
        names = [str(name) for name in self._workflow.get("frame_names", [])]
        if self._current_frame not in names:
            return None
        index = names.index(self._current_frame)
        anchors = set(self._normalized_anchors(self._workflow.get("anchors", {})))
        states = self.frame_states
        boundaries = anchors | {
            name
            for name, state in states.items()
            if state.get("visibility") in _TERMINAL_VISIBILITY
        }
        left = max((i for i in range(index) if names[i] in boundaries), default=0)
        right = min(
            (i for i in range(index + 1, len(names)) if names[i] in boundaries),
            default=len(names) - 1,
        )
        return left, right

    def cancel(self, *, wait_msec: int = 0) -> None:
        worker = self._worker
        if worker is None:
            return
        self._cancelling = True
        self._workflow["status"] = "cancelling"
        self._save_and_emit()
        worker.cancel()
        if wait_msec > 0 and hasattr(worker, "wait"):
            worker.wait(wait_msec)

    def stop(self, *, wait_msec: int) -> None:
        """Stop inference before the project closes and restore the state before it."""
        if self._worker is None:
            return
        self.cancel(wait_msec=wait_msec)
        self._invalidate_callbacks()
        self._workflow["status"] = self._stable_status
        self._save_and_emit()

    def accept_candidate(self) -> str:
        """Activate the candidate run and return its ID.

        Raise if hard failures remain. Soft QA warnings are advisory and are
        recorded as accepted by default.
        """

        store = self._require_store()
        if self.is_running:
            raise RuntimeError("Cannot accept a candidate while inference is running")
        run_id = self.candidate_run_id
        if not run_id:
            raise RuntimeError("There is no Auto Mask candidate to accept")
        qc = store.load_qc(run_id)
        hard_failures = int(qc.get("hard_failures", 0))
        if hard_failures:
            raise RuntimeError("Candidate still contains unresolved hard failures")
        if int(qc.get("needs_review_count", 0)):
            for record in qc.get("frames", []):
                if bool(record.get("needs_review")) and not bool(record.get("hard_failure")):
                    record["operator_disposition"] = "accepted_by_default"
                    record["qa_warning"] = True
                    record["needs_review"] = False
                    record["status"] = "accepted_by_default"
            qc["needs_review_count"] = 0
            qc["status"] = "ready_to_accept"
            qc["review_intervals"] = []
            store.revise_candidate_qc(run_id, qc)
            self._apply_qc_to_frame_states(qc)
        manifest = store.load_manifest(run_id)
        if manifest.get("status") == "candidate":
            store.mark_ready_to_accept(run_id, qc)
        elif manifest.get("status") != "ready_to_accept":
            raise RuntimeError(
                f"Candidate {run_id} cannot be accepted from {manifest.get('status')}"
            )
        store.activate_run(run_id)
        self._workflow.update(
            {
                "status": "accepted",
                "accepted_run_id": run_id,
                "candidate_run_id": run_id,
            }
        )
        states = self.frame_states
        for state in states.values():
            if state.get("visibility") in _TERMINAL_VISIBILITY:
                continue
            state["accepted"] = True
            state["display_state"] = "accepted"
        self._workflow["frames"] = states
        self._stable_status = "accepted"
        self._save_and_emit()
        self.project_mask_mode_requested.emit("auto")
        self.candidate_accepted.emit(run_id)
        return run_id

    def _on_progress(
        self,
        worker: Any,
        token: str,
        identity: str,
        percent: int,
        label: str,
    ) -> None:
        if self._callback_is_current(worker, token, identity):
            self.progress_changed.emit(int(percent), str(label))

    def _on_done(
        self,
        worker: Any,
        token: str,
        identity: str,
        summary: Mapping[str, Any],
    ) -> None:
        if not self._callback_is_current(worker, token, identity):
            return
        store = self._require_store()
        disk_workflow = store.load_workflow() or {}
        run_id = summary.get("candidate_run_id")
        disk_run_id = disk_workflow.get("candidate_run_id")
        if not run_id or run_id != disk_run_id:
            self._handle_current_failure(
                "Ignored Auto Mask result whose run ID does not match the project workflow"
            )
            return
        qc = store.load_qc(str(run_id))
        self._workflow = dict(disk_workflow)
        self._workflow["candidate_run_id"] = str(run_id)
        self._apply_qc_to_frame_states(qc)
        if int(qc.get("hard_failures", 0)) or int(qc.get("needs_review_count", 0)):
            self._workflow["status"] = "review_required"
        else:
            manifest = store.load_manifest(str(run_id))
            if manifest.get("status") == "candidate":
                store.mark_ready_to_accept(str(run_id), qc)
            self._workflow["status"] = "ready_to_accept"
        self._stable_status = str(self._workflow["status"])
        self._save_and_emit()
        self.candidate_completed.emit(dict(summary))

    def _on_failed(
        self,
        worker: Any,
        token: str,
        identity: str,
        message: str,
    ) -> None:
        if not self._callback_is_current(worker, token, identity):
            return
        if self._cancelling:
            self._workflow["status"] = self._stable_status
            self._workflow.pop("last_error", None)
            self._save_and_emit()
            self.status_changed.emit("Auto Mask inference cancelled; candidate data preserved")
            return
        self._handle_current_failure(str(message))

    def _on_finished(
        self,
        worker: Any,
        token: str,
        identity: str,
    ) -> None:
        if not self._callback_is_current(worker, token, identity):
            return
        self._worker = None
        self._operation_token = ""
        self._cancelling = False
        self.busy_changed.emit(False)

    def _handle_current_failure(self, message: str) -> None:
        self._workflow["status"] = "failed"
        self._workflow["last_error"] = message
        self._save_and_emit()
        self.failed.emit(message)

    def _apply_qc_to_frame_states(self, qc: Mapping[str, Any]) -> None:
        states = self.frame_states
        for record in qc.get("frames", []):
            if not isinstance(record, Mapping):
                continue
            frame_name = str(record.get("frame", record.get("frame_name", "")))
            if not frame_name or frame_name not in states:
                continue
            state = states[frame_name]
            state["qc"] = dict(record)
            status = str(record.get("status", record.get("severity", ""))).lower()
            flags = {str(flag) for flag in record.get("flags", [])}
            hard_failure = bool(record.get("hard_failure")) or status in {
                "fail",
                "failed",
                "error",
                "hard_failure",
            }
            if "missing" in flags or "decode_error" in flags:
                hard_failure = True
            if hard_failure:
                state["display_state"] = "failed"
            elif bool(record.get("needs_review")) or status in {"warn", "review"}:
                state["display_state"] = "needs_review"
            elif state.get("visibility") in _TERMINAL_VISIBILITY:
                state["display_state"] = str(state["visibility"])
            elif state.get("source") in {"manual_anchor", "manual_override"}:
                state["display_state"] = str(state["source"])
            else:
                state["display_state"] = "inferred_pass"
            states[frame_name] = state
        self._workflow["frames"] = states
        self._workflow["review_interval_count"] = len(qc.get("review_intervals", []))

    def _has_body_polygon(self, frame_name: str) -> bool:
        annotation_path = self._project_path / "annotations" / "default.json"
        try:
            annotation = load_annotation(annotation_path)
        except (OSError, ValueError):
            return False
        for polygon in annotation.frame_polygons.get(frame_name, []):
            if polygon.visible and polygon.label == "body" and polygon.vertex_count >= 3:
                return True
        return False

    @staticmethod
    def _normalized_anchors(raw: Any) -> dict[str, dict[str, str]]:
        if not isinstance(raw, Mapping):
            return {}
        anchors: dict[str, dict[str, str]] = {}
        for name, value in raw.items():
            spec = value if isinstance(value, Mapping) else {}
            source = str(spec.get("source", "manual_anchor"))
            if source == "manual":
                source = "manual_anchor"
            visibility = str(spec.get("visibility", "present"))
            if source in {"manual_anchor", "manual_override"} and visibility in _VISIBLE:
                anchors[str(name)] = {
                    "source": source,
                    "visibility": visibility,
                }
        return anchors

    @staticmethod
    def _display_state(state: Mapping[str, Any]) -> str:
        visibility = str(state.get("visibility", "present"))
        if visibility in _TERMINAL_VISIBILITY:
            return visibility
        if state.get("accepted"):
            return "accepted"
        source = state.get("source")
        if source in {"manual_anchor", "manual_override"}:
            return str(source)
        if state.get("suggested"):
            return "suggested"
        return "pending"

    @staticmethod
    def _is_ready_to_infer(
        states: Mapping[str, Mapping[str, Any]],
        anchors: Mapping[str, Mapping[str, str]],
    ) -> bool:
        if not anchors:
            return False
        suggested = [
            state
            for state in states.values()
            if bool(state.get("suggested")) and not bool(state.get("disabled"))
        ]
        return bool(suggested) and all(bool(state.get("resolved")) for state in suggested)

    def _save_and_emit(self) -> None:
        store = self._require_store()
        store.save_workflow(self._workflow)
        reloaded = store.load_workflow()
        if reloaded is not None:
            self._workflow = reloaded
        self._emit_state()

    def _emit_state(self) -> None:
        self.workflow_changed.emit(self.workflow)
        self.frame_states_changed.emit(self.frame_states)

    def _callback_is_current(
        self,
        worker: Any,
        token: str,
        identity: str,
    ) -> bool:
        return (
            worker is self._worker
            and token == self._operation_token
            and identity == self._project_identity
        )

    def _invalidate_callbacks(self) -> None:
        self._operation_token = uuid.uuid4().hex
        self._worker = None
        self._cancelling = False

    def _require_project(self) -> None:
        if self._project_path is None or self._store is None:
            raise RuntimeError("No OpenFCD project is open")

    def _require_store(self) -> AutoMaskStore:
        self._require_project()
        assert self._store is not None
        return self._store

    def _require_current_frame(self) -> str:
        if not self._current_frame:
            raise RuntimeError("No image frame is selected")
        return self._current_frame


__all__ = ["AutoMaskWorkflowController", "suggest_annotation_frames"]
