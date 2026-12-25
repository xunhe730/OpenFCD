from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QObject, pyqtSignal

from openfcd.gui.controllers.auto_mask_workflow_controller import (
    AutoMaskWorkflowController,
    suggest_annotation_frames,
)
from openfcd.io.auto_mask_store import AutoMaskStore


@pytest.fixture(scope="module", autouse=True)
def qapp():
    return QCoreApplication.instance() or QCoreApplication([])


class FakeWorker(QObject):
    auto_mask_done = pyqtSignal(dict)
    auto_mask_failed = pyqtSignal(str)
    auto_mask_progress = pyqtSignal(int, str)
    finished = pyqtSignal()

    def __init__(self, project_path: Path, **kwargs) -> None:
        super().__init__()
        self.project_path = Path(project_path)
        self.kwargs = kwargs
        self.started = False
        self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def wait(self, _msec: int) -> bool:
        return True


def _paths(count: int) -> list[Path]:
    return [Path(f"/frames/Img{index:06d}.png") for index in range(count)]


def _ready_controller(tmp_path: Path) -> tuple[AutoMaskWorkflowController, list[FakeWorker]]:
    workers: list[FakeWorker] = []

    def factory(project_path: Path, **kwargs):
        worker = FakeWorker(project_path, **kwargs)
        workers.append(worker)
        return worker

    project = tmp_path / "project.ofcd"
    project.mkdir(parents=True)
    controller = AutoMaskWorkflowController(worker_factory=factory)
    controller.open_project(project, frame_paths=_paths(3))
    suggestions = controller.prepare(include_change_peaks=False)
    for frame_name in suggestions:
        controller.mark_frame(
            frame_name,
            "present" if frame_name == suggestions[0] else "skipped",
            polygon_available=True,
        )
    assert controller.workflow["status"] == "ready_to_infer"
    return controller, workers


def _write_candidate(project: Path, run_id: str, frame_names: list[str]) -> None:
    store = AutoMaskStore(project)
    store.create_run(run_id, frame_names, (4, 5))
    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 1:4] = True
    for name in frame_names:
        store.write_frame(
            run_id,
            name,
            mask,
            visibility="present",
            source="sam2",
            confidence=0.8,
        )
    store.finalize_run(
        run_id,
        {
            "status": "ready_to_accept",
            "hard_failures": 0,
            "needs_review_count": 0,
            "frames": [{"frame": name, "needs_review": False, "flags": []} for name in frame_names],
        },
    )
    workflow = store.load_workflow() or {}
    workflow.update({"status": "ready_to_accept", "candidate_run_id": run_id})
    store.save_workflow(workflow)


def test_suggestions_cover_first_last_and_maximum_gap() -> None:
    selected = suggest_annotation_frames(_paths(1201), max_change_peaks=0)

    assert selected == [
        "Img000000.png",
        "Img000500.png",
        "Img001000.png",
        "Img001200.png",
    ]


def test_thumbnail_difference_adds_bounded_transition_peak() -> None:
    paths = _paths(301)

    def loader(path: Path) -> np.ndarray:
        index = int(path.stem.removeprefix("Img"))
        value = 0.0 if index < 200 else 255.0
        return np.full((8, 8), value, dtype=np.float32)

    selected = suggest_annotation_frames(
        paths,
        max_gap=500,
        sample_stride=25,
        max_change_peaks=2,
        min_peak_distance=50,
        thumbnail_loader=loader,
    )

    assert selected[0] == "Img000000.png"
    assert selected[-1] == "Img000300.png"
    assert "Img000200.png" in selected


def test_prepare_and_explicit_visibility_provenance_resume(tmp_path: Path) -> None:
    project = tmp_path / "resume.ofcd"
    project.mkdir()
    paths = _paths(501)
    controller = AutoMaskWorkflowController()
    controller.open_project(project, frame_paths=paths)

    suggestions = controller.prepare(include_change_peaks=False)
    assert suggestions == ["Img000000.png", "Img000500.png"]
    assert controller.frame_states["Img000000.png"]["display_state"] == "suggested"

    controller.mark_frame("Img000000.png", "partial", polygon_available=True)
    controller.mark_frame("Img000500.png", "absent")

    assert controller.workflow["status"] == "ready_to_infer"
    assert controller.workflow["anchors"]["Img000000.png"] == {
        "source": "manual_anchor",
        "visibility": "partial",
    }
    assert controller.frame_states["Img000500.png"]["display_state"] == "absent"

    resumed = AutoMaskWorkflowController()
    resumed.open_project(project)
    assert resumed.workflow["status"] == "ready_to_infer"
    assert resumed.workflow["anchors"] == controller.workflow["anchors"]
    assert resumed.frame_states["Img000500.png"]["visibility"] == "absent"


def test_disabled_frames_are_not_suggested_but_reenable_recomputes_before_inference(
    tmp_path: Path,
) -> None:
    project = tmp_path / "disabled.ofcd"
    project.mkdir()
    paths = _paths(1001)
    controller = AutoMaskWorkflowController()
    controller.open_project(
        project,
        frame_paths=paths,
        disabled_indices=[0, 500],
    )

    suggested = controller.prepare(include_change_peaks=False)

    assert paths[0].name not in suggested
    assert paths[500].name not in suggested
    assert controller.frame_states[paths[0].name]["disabled"] is True

    controller.set_disabled_indices([500])

    assert paths[0].name in controller.workflow["suggested_frames"]
    assert controller.frame_states[paths[0].name]["disabled"] is False
    assert controller.workflow["status"] == "annotating"


def test_reenable_after_accept_keeps_existing_candidate_active(tmp_path: Path) -> None:
    controller, workers = _ready_controller(tmp_path)
    frame_names = list(controller.workflow["frame_names"])
    _write_candidate(controller.project_path, "accepted-all", frame_names)
    controller.open_project(
        controller.project_path,
        frame_paths=_paths(3),
        disabled_indices=[1],
    )
    assert controller.accept_candidate() == "accepted-all"

    controller.set_disabled_indices([])

    assert controller.workflow["status"] == "accepted"
    assert controller.candidate_run_id == "accepted-all"
    assert controller.frame_states[frame_names[1]]["disabled"] is False


def test_candidate_state_transition_and_acceptance(tmp_path: Path) -> None:
    controller, workers = _ready_controller(tmp_path)
    busy: list[bool] = []
    accepted: list[str] = []
    controller.busy_changed.connect(busy.append)
    controller.candidate_accepted.connect(accepted.append)

    worker = controller.start_candidate_inference(backend="fake")
    assert worker is workers[0]
    assert worker.started
    assert controller.workflow["status"] == "inferring"
    assert busy == [True]

    frame_names = list(controller.workflow["frame_names"])
    _write_candidate(controller.project_path, "candidate-1", frame_names)
    worker.auto_mask_done.emit({"candidate_run_id": "candidate-1"})
    worker.finished.emit()

    assert controller.workflow["status"] == "ready_to_accept"
    assert controller.is_running is False
    assert busy == [True, False]
    assert controller.accept_candidate() == "candidate-1"
    assert AutoMaskStore(controller.project_path).load_active()["run_id"] == "candidate-1"
    assert accepted == ["candidate-1"]


def test_cancel_restores_stable_state_and_preserves_workflow(tmp_path: Path) -> None:
    controller, workers = _ready_controller(tmp_path)
    worker = controller.start_candidate_inference(backend="fake")

    controller.cancel()
    assert worker.cancelled
    assert controller.workflow["status"] == "cancelling"

    worker.auto_mask_failed.emit("Auto-mask cancelled")
    worker.finished.emit()
    assert controller.workflow["status"] == "ready_to_infer"
    assert controller.is_running is False


def test_stale_callback_after_project_switch_is_ignored(tmp_path: Path) -> None:
    controller, workers = _ready_controller(tmp_path / "first")
    old_worker = controller.start_candidate_inference(backend="fake")

    second = tmp_path / "second.ofcd"
    second.mkdir()
    controller.open_project(second, frame_paths=_paths(2))
    controller.prepare(include_change_peaks=False)
    before = controller.workflow
    failures: list[str] = []
    controller.failed.connect(failures.append)

    old_worker.auto_mask_done.emit({"candidate_run_id": "stale"})
    old_worker.auto_mask_failed.emit("stale failure")
    old_worker.finished.emit()

    assert controller.project_path == second.resolve()
    assert controller.workflow == before
    assert failures == []


def test_accept_allows_unconfirmed_soft_review_warning(tmp_path: Path) -> None:
    project = tmp_path / "review.ofcd"
    project.mkdir()
    controller = AutoMaskWorkflowController()
    controller.open_project(project, frame_paths=_paths(1))
    controller.prepare(include_change_peaks=False)
    controller.mark_frame("Img000000.png", "present", polygon_available=True)

    store = AutoMaskStore(project)
    store.create_run("review", ["Img000000.png"], (3, 3))
    store.write_frame(
        "review",
        "Img000000.png",
        np.ones((3, 3), dtype=bool),
        visibility="present",
        source="sam2",
        confidence=0.2,
    )
    store.finalize_run(
        "review",
        {
            "hard_failures": 0,
            "needs_review_count": 1,
            "frames": [{"frame": "Img000000.png", "needs_review": True}],
        },
    )
    workflow = store.load_workflow()
    workflow.update({"status": "review_required", "candidate_run_id": "review"})
    store.save_workflow(workflow)
    controller.open_project(project)

    assert controller.accept_candidate() == "review"
    assert store.load_active()["run_id"] == "review"
    qc = store.load_qc("review")
    assert qc["needs_review_count"] == 0
    assert qc["frames"][0]["operator_disposition"] == "accepted_by_default"


def test_acknowledge_soft_review_interval_does_not_create_anchor_or_reinfer(
    tmp_path: Path,
) -> None:
    project = tmp_path / "ack.ofcd"
    project.mkdir()
    names = [path.name for path in _paths(3)]
    controller = AutoMaskWorkflowController()
    controller.open_project(project, frame_paths=_paths(3))
    controller.prepare(include_change_peaks=False)
    controller.mark_frame(names[0], "present", polygon_available=True)
    controller.mark_frame(names[-1], "skipped")

    store = AutoMaskStore(project)
    store.create_run("candidate", names, (3, 3))
    for name in names:
        store.write_frame(
            "candidate",
            name,
            np.ones((3, 3), dtype=bool),
            visibility="present",
            source="sam2",
            confidence=0.8,
        )
    qc = {
        "status": "review_required",
        "hard_failures": 0,
        "needs_review_count": 1,
        "frames": [
            {
                "frame": name,
                "status": "review" if index == 1 else "pass",
                "hard_failure": False,
                "needs_review": index == 1,
                "flags": ["local_area_anomaly"] if index == 1 else [],
            }
            for index, name in enumerate(names)
        ],
        "review_intervals": [
            {
                "start_index": 1,
                "end_index": 1,
                "severity": "review",
                "representative_frames": [names[1]],
            }
        ],
    }
    store.finalize_run("candidate", qc)
    workflow = store.load_workflow() or {}
    workflow.update({"status": "review_required", "candidate_run_id": "candidate"})
    store.save_workflow(workflow)
    controller.open_project(project, frame_paths=_paths(3))
    controller._apply_qc_to_frame_states(qc)
    controller.set_current_frame(names[1])

    assert controller.acknowledge_current_review_interval() == (1, 1)
    assert controller.workflow["status"] == "ready_to_accept"
    assert names[1] not in controller.workflow["anchors"]
    assert store.load_qc("candidate")["needs_review_count"] == 0


def test_corrected_frame_is_reinferred_up_to_the_neighbouring_anchors(tmp_path: Path) -> None:
    project = tmp_path / "range.ofcd"
    project.mkdir()
    names = [path.name for path in _paths(9)]
    controller = AutoMaskWorkflowController()
    controller.open_project(project, frame_paths=_paths(9))
    controller.prepare(include_change_peaks=False)
    for index in (0, 2, 7):
        controller.mark_frame(names[index], "present", polygon_available=True)
    workflow = AutoMaskStore(project).load_workflow()
    workflow.update({"status": "review_required", "candidate_run_id": "candidate"})
    AutoMaskStore(project).save_workflow(workflow)
    controller.open_project(project, frame_paths=_paths(9))

    controller.mark_frame(names[4], "present", polygon_available=True, manual_override=True)
    controller.set_current_frame(names[4])

    assert controller.current_reinference_range() == (2, 7)


def test_closing_during_inference_restores_the_state_before_it(tmp_path: Path) -> None:
    controller, workers = _ready_controller(tmp_path)
    controller.start_candidate_inference()
    controller.stop(wait_msec=10)

    assert workers[0].cancelled
    assert not controller.is_running
    assert AutoMaskStore(controller.project_path).load_workflow()["status"] == "ready_to_infer"


@pytest.mark.parametrize("status", ["inferring", "reinferring", "cancelling", "cancelled"])
def test_interrupted_inference_can_be_started_again(tmp_path: Path, status: str) -> None:
    controller, workers = _ready_controller(tmp_path)
    store = AutoMaskStore(controller.project_path)
    store.save_workflow(
        {**store.load_workflow(), "status": status, "candidate_run_id": "incomplete"}
    )
    controller.open_project(controller.project_path, frame_paths=_paths(3))

    assert controller.workflow["status"] == "ready_to_infer"
    assert controller.candidate_run_id is None
    controller.start_candidate_inference()
    assert workers[-1].started
