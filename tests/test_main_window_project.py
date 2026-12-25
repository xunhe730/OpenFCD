"""Frame computation, reference choice and project switching in the main window."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QDialog, QMessageBox

from openfcd.core.reference_candidates import (
    activate_candidate,
    approve_candidate,
    register_candidate,
    write_candidate,
)
from openfcd.gui.controllers import single_frame_runner
from openfcd.gui.mainwindow import MainWindow
from openfcd.io.annotation import PolygonData
from openfcd.io.annotation import save as save_annotation
from openfcd.io.scene import SceneSpec, SceneType
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.inputs import resolve_reference
from openfcd.pipeline.runner import PipelineRunner
from tests.checkerboard_project import write_checkerboard_project


class _FakeWorker(QObject):
    """A frame worker whose signals the test emits."""

    frame_done = pyqtSignal(object, object)
    frame_failed = pyqtSignal(str)
    frame_progress = pyqtSignal(int, str)
    reference_resolved = pyqtSignal(object)
    finished = pyqtSignal()
    started: list[_FakeWorker] = []

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.project = kwargs["project"]
        self.frame_path = kwargs["frame_path"]
        self.cached_reference = kwargs["cached_reference"]

    def start(self) -> None:
        _FakeWorker.started.append(self)

    def cancel(self) -> None:
        pass

    def wait(self, _msec: int) -> bool:
        return True

    def finish(self, value: float) -> None:
        eta = np.full((128, 160), value)
        self.frame_done.emit(eta, eta)
        self.finished.emit()


@pytest.fixture
def messages(monkeypatch) -> list[str]:
    """Titles of the message boxes shown."""
    shown: list[str] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda _parent, title, _text: shown.append(title))
    return shown


@pytest.fixture
def window(qapp, tmp_path, monkeypatch, messages):
    _FakeWorker.started = []
    monkeypatch.setattr(single_frame_runner, "SingleFrameWorker", _FakeWorker)
    win = MainWindow()
    win._session.open_project(write_checkerboard_project(tmp_path / "a", n_frames=4))
    yield win
    win._session.save()
    win.close()


def _answer(monkeypatch, button) -> list[str]:
    asked: list[str] = []

    def question(_parent, title, *_args):
        asked.append(title)
        return button

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def test_queued_frames_are_cached_under_their_own_index(window) -> None:
    window._on_slider_frame_changed(0)
    window._on_compute_frames([1, 3])
    _FakeWorker.started[0].finish(1.0)
    _FakeWorker.started[1].finish(3.0)

    assert [w.frame_path.name for w in _FakeWorker.started] == ["frame_001.png", "frame_003.png"]
    assert {i: float(eta[0, 0]) for i, eta in window._frame_eta_cache.items()} == {1: 1.0, 3: 3.0}


def test_frame_disabled_while_queued_does_not_stop_the_queue(window) -> None:
    window._on_compute_frames([0, 1, 2])
    window._on_disable_frames([1])
    _FakeWorker.started[0].finish(0.0)
    assert [w.frame_path.name for w in _FakeWorker.started] == ["frame_000.png", "frame_002.png"]


def test_frame_computation_leaves_the_open_project_alone(window) -> None:
    window._on_compute_frame(0)
    resolve_reference(_FakeWorker.started[0].project, window._session.project_path)
    assert window._session.project.reference.candidates == []
    assert window._session.project.reference.active_id == ""


def test_tuning_values_of_the_image_panel_are_used(window) -> None:
    panel = window._properties.image_properties_panel
    panel._taper_alpha_spin.setValue(0.2)
    panel._edge_nan_spin.setValue(1.5)
    window._on_compute_frame(0)

    process = _FakeWorker.started[0].project.process
    assert (process.taper.alpha, process.edge_nan_mm) == (0.2, 1.5)


def test_result_is_shown_on_the_computed_frame_only(window, monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(
        window._preview,
        "show_eta_overlay",
        lambda eta, **_: shown.append((window._current_frame_idx, float(eta[0, 0]))),
    )
    window._on_slider_frame_changed(1)
    window._on_compute_frame(1)
    window._current_frame_idx = 2
    _FakeWorker.started[0].finish(5.0)
    assert shown == []

    window._current_frame_idx = 1
    window._reapply_run_eta()
    assert shown == [(1, 5.0)]


def test_cancel_and_failure_drop_the_queued_frames(window, messages) -> None:
    window._on_compute_frames([0, 1, 2])
    window._on_cancel()
    _FakeWorker.started[0].frame_failed.emit("Cancelled")
    _FakeWorker.started[0].finished.emit()
    assert len(_FakeWorker.started) == 1

    window._on_compute_frames([0, 1, 2])
    _FakeWorker.started[1].frame_failed.emit("unreadable image")
    _FakeWorker.started[1].finished.emit()
    assert len(_FakeWorker.started) == 2
    assert messages == ["Compute Failed"]


def test_result_of_the_previous_project_is_ignored(window, tmp_path) -> None:
    window._on_compute_frame(0)
    window._session.open_project(write_checkerboard_project(tmp_path / "b"))
    worker = _FakeWorker.started[0]
    worker.reference_resolved.emit(np.zeros((128, 160)))
    worker.finish(1.0)

    assert window._frame_eta_cache == {}
    assert window._session.get_cached_reference() is None


def _activate_candidate(window) -> None:
    session = window._session
    candidate = write_candidate(
        session.project_path,
        candidate_id="flat",
        label="flat",
        kind="single",
        array=np.full((128, 160), 77.0),
        mask=None,
        graph={"nodes": []},
    )
    register_candidate(session.project, candidate)
    approve_candidate(session.project.reference.candidates[-1])
    activate_candidate(session.project, "flat")
    assert np.all(resolve_reference(session.project, session.project_path) == 77.0)


def test_frame_chosen_as_reference_replaces_an_active_candidate(window) -> None:
    _activate_candidate(window)
    window._on_set_reference(1)

    session = window._session
    assert session.project.reference.source == "frame_001.png"
    assert not np.all(resolve_reference(session.project, session.project_path) == 77.0)
    assert all(c["status"] != "active" for c in session.project.reference.candidates)


def test_image_chosen_as_reference_replaces_an_active_candidate(window) -> None:
    _activate_candidate(window)
    session = window._session
    image = session.project_path / "reference_built.npy"
    np.save(image, np.full((128, 160), 33.0))
    window._on_set_reference_path(str(image))

    assert np.all(resolve_reference(session.project, session.project_path) == 33.0)


def test_built_reference_replaces_an_active_candidate(window) -> None:
    _activate_candidate(window)
    session = window._session
    window._auto_build_reference(session.project, session.project_path, window._frames, "mean")

    assert session.project.reference.active_id == ""
    assert not np.all(resolve_reference(session.project, session.project_path) == 77.0)


def test_rebuilt_reference_is_not_served_from_the_cache(window) -> None:
    session = window._session
    build = window._auto_build_reference
    build(session.project, session.project_path, window._frames, "mean")
    window._on_compute_frame(0)
    _FakeWorker.started[0].reference_resolved.emit(np.zeros((128, 160)))
    _FakeWorker.started[0].finish(0.0)
    window._on_compute_frame(0)
    assert _FakeWorker.started[1].cached_reference is not None
    _FakeWorker.started[1].finish(0.0)

    build(session.project, session.project_path, window._frames, "mean")
    window._on_compute_frame(0)
    assert _FakeWorker.started[2].cached_reference is None


def _pick_frames(monkeypatch, positions: list[int]) -> None:
    class _Picker:
        DialogCode = QDialog.DialogCode
        auto_ref_enabled = False
        auto_ref_reducer = "mean"

        def __init__(self, _parent, frames, unchecked) -> None:
            self.selected_frames = [frames[i] for i in positions]

        def exec(self):
            return QDialog.DialogCode.Accepted

    monkeypatch.setattr("openfcd.gui.dialogs.image_picker.ImagePickerDialog", _Picker)


def test_frame_selection_survives_reopening(window, monkeypatch) -> None:
    session = window._session
    names = [path.name for path in window._frames]
    _pick_frames(monkeypatch, [1, 2])
    window._on_reimport_frames()
    assert session.project.data.disabled_frame_indices == [0, 3]

    session.open_project(session.project_path)
    assert [path.name for path in window._frames] == names
    assert session.project.data.disabled_frame_indices == [0, 3]
    assert session.project.reference.source == "ref.png"


def test_run_state_is_saved_with_edits_made_during_the_run(window) -> None:
    session = window._session
    session.add_scene(
        SceneSpec(
            id="s1", name="s1", type=SceneType.RMS, frame_indices=[0], created_at="2026-01-01"
        )
    )
    session.save()
    session.annotation.dilate_cells = 2.5
    window._on_run_finished("run-latest")

    reopened = FileSessionStore.open(session.project_path)
    assert reopened.last_run_id == "run-latest"
    assert [s.run_id for s in reopened.scenes] == ["run-latest"]
    assert reopened.annotation.dilate_cells == 2.5
    assert not session.is_dirty


def test_unsaved_changes_are_offered_for_saving_before_another_project_opens(
    window, tmp_path, monkeypatch
) -> None:
    session = window._session
    first = session.project_path
    second = write_checkerboard_project(tmp_path / "b")
    session.project.process.flatfield_sigma = 12.0
    session.mark_dirty()

    asked = _answer(monkeypatch, QMessageBox.StandardButton.Cancel)
    window._open_project_path(str(second))
    assert session.project_path == first
    assert asked == ["Unsaved Changes"]

    _answer(monkeypatch, QMessageBox.StandardButton.Save)
    window._open_project_path(str(second))
    assert session.project_path == second
    assert FileSessionStore.open(first).project.process.flatfield_sigma == 12.0


def test_project_stays_open_if_another_one_cannot_be_read(window, tmp_path, messages) -> None:
    first = window._session.project_path
    broken = tmp_path / "broken.ofcd"
    broken.mkdir()
    (broken / "project.yaml").write_text("name: [", encoding="utf-8")
    window._open_project_path(str(broken))

    assert messages == ["Open Failed"]
    assert window._session.project_path == first
    assert window._session.project.name == "checkerboard"


def test_saving_clears_the_unsaved_marker(window) -> None:
    window._session.mark_dirty()
    assert window._title_bar.is_dirty
    window._session.save()
    assert not window._title_bar.is_dirty


@pytest.mark.parametrize("n_frames", [1, 2])
def test_opening_a_project_shows_its_first_frame(window, tmp_path, n_frames) -> None:
    window._navigate_to_frame_name("frame_003.png")
    window._center_stack.setCurrentWidget(window._scene_container)
    loaded = []
    window._preview.set_image_async = lambda path: loaded.append(path)
    window._session.open_project(write_checkerboard_project(tmp_path / "b", n_frames=n_frames))

    assert window._current_frame_idx == 0
    assert loaded[-1] == window._frames[0]
    assert window._center_stack.currentWidget() is window._preview


@pytest.fixture
def running(window, monkeypatch):
    """Start a run that waits until the returned event is set or it is cancelled."""
    started, proceed = threading.Event(), threading.Event()
    run_stages = PipelineRunner.iter

    def wait_then_run(self, ctx, cancel=None):
        started.set()
        while not proceed.is_set() and not cancel.is_cancelled:
            time.sleep(0.005)
        yield from run_stages(self, ctx, cancel)

    monkeypatch.setattr(PipelineRunner, "iter", wait_then_run)
    window._on_run()
    assert started.wait(30)
    return proceed


def test_frames_disabled_during_a_run_stay_disabled(window, running, qapp) -> None:
    window._on_disable_frames([2])
    running.set()
    deadline = time.monotonic() + 60
    while window._run_ctrl._worker is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)

    reopened = FileSessionStore.open(window._session.project_path)
    assert reopened.last_run_id == "run-latest"
    assert reopened.project.data.disabled_frame_indices == [2]


def test_changes_saved_on_closing_during_a_run_are_kept(window, running, monkeypatch) -> None:
    project_path = window._session.project_path
    window._session.annotation.dilate_cells = 7.5
    window._session.mark_dirty()
    _answer(monkeypatch, QMessageBox.StandardButton.Save)
    window.close()

    assert not window._run_ctrl.is_running
    assert FileSessionStore.open(project_path).annotation.dilate_cells == 7.5


def test_closing_waits_for_a_running_image_export(window, tmp_path) -> None:
    image = QImage(2000, 2000, QImage.Format.Format_RGB32)
    image.fill(0)
    window._exporter._start_view_export_worker(image, tmp_path / "view.png")
    worker = window._exporter._view_export_worker
    window.close()

    assert worker.isFinished()
    assert (tmp_path / "view.png").exists()


def test_scene_edit_made_during_an_export_is_kept(window, tmp_path) -> None:
    session = window._session
    session.add_scene(SceneSpec(id="s1", name="before", type=SceneType.RMS, frame_indices=[0]))
    window._current_scene_id = "s1"
    session.update_scene(session.scenes[0].model_copy(update={"name": "edited"}))
    window._exporter._on_scene_export_finished("s1", str(tmp_path / "s1.png"), "")

    reopened = FileSessionStore.open(session.project_path)
    assert [spec.name for spec in reopened.scenes] == ["edited"]


def test_auto_mask_does_not_start_during_a_frame_computation(window, messages) -> None:
    window._on_compute_frame(0)
    window._on_auto_mask_infer()
    assert messages == ["Computation in Progress"]


def test_auto_mask_result_keeps_other_unsaved_annotation_changes(window) -> None:
    session = window._session
    on_disk = session.annotation.model_copy(deep=True)
    on_disk.frame_polygons["frame_000.png"] = [
        PolygonData(vertices=[[1.0, 1.0], [1.0, 9.0], [9.0, 9.0]], label="body")
    ]
    save_annotation(session.project_path / "annotations" / "default.json", on_disk)
    session.annotation.dilate_cells = 7.5
    window._on_auto_mask_candidate_completed({})

    saved = FileSessionStore.open(session.project_path).annotation
    assert saved.dilate_cells == 7.5
    assert list(saved.frame_polygons) == ["frame_000.png"]


def test_exporting_a_scene_keeps_the_position_of_the_scene_shown(window, monkeypatch) -> None:
    for scene_id in ("s1", "s2"):
        window._session.add_scene(
            SceneSpec(id=scene_id, name=scene_id, type=SceneType.ETA_MAP, frame_indices=[0, 1, 2])
        )
    window._current_scene_id = "s1"
    monkeypatch.setattr(window._scene_container, "current_slider_value", lambda: 2)
    monkeypatch.setattr(window._exporter, "export_current_scene_rendered", lambda _fmt: None)
    window._exporter.on_export_scene_png("s2")
    assert window._current_scene_id == "s2"
    assert window._scene_slider_pos["s1"] == 2


def test_reimport_starts_with_the_disabled_frames_unchecked(window, monkeypatch) -> None:
    window._session.project.data.disabled_frame_indices = [1]
    offered = []

    class _Picker:
        DialogCode = QDialog.DialogCode

        def __init__(self, _parent, frames, unchecked) -> None:
            offered.append(list(unchecked))

        def exec(self):
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr("openfcd.gui.dialogs.image_picker.ImagePickerDialog", _Picker)
    window._on_reimport_frames()
    assert offered == [[1]]


def _wait_for_run(window, qapp) -> None:
    deadline = time.monotonic() + 60
    while window._run_ctrl._worker is not None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    qapp.processEvents()


def test_previous_results_are_shown_again_after_a_failed_run(window, qapp, monkeypatch) -> None:
    window._on_run()
    _wait_for_run(window, qapp)
    assert window._run_eta_frames is not None

    def fail(self, ctx, cancel=None):
        raise RuntimeError("disk full")

    monkeypatch.setattr(PipelineRunner, "iter", fail)
    window._on_run()
    assert window._run_eta_frames is None
    _wait_for_run(window, qapp)
    assert window._run_eta_frames is not None
    assert window._loaded_run_id == "run-latest"
