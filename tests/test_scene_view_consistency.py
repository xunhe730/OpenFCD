"""The scene on display stays the selected one while the project changes around it."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtWidgets import QMessageBox

from openfcd.gui.mainwindow import MainWindow
from openfcd.gui.panels.properties.viz_settings import VizSettingsPanel
from openfcd.io.annotation import PolygonData
from openfcd.io.result import HDF5ResultStore
from openfcd.io.scene import SceneSpec, SceneType
from openfcd.io.store import FileSessionStore
from tests.checkerboard_project import write_checkerboard_project

N_FRAMES = 4


def _write_run(project_dir: Path, run_id: str, value: float, n_frames: int = N_FRAMES) -> None:
    run_dir = project_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(n_frames):
            eta = np.full((16, 20), value + i)
            store.write_frame(
                "default", i, eta, {"status": "ok", "frame_path": f"frame_{i:03d}.png"}
            )
    session = FileSessionStore.open(project_dir)
    session.record_run(run_id, {"run_id": run_id, "status": "success"})
    session.close()


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda *_args: None)
    monkeypatch.setattr(
        QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes, raising=True
    )
    project_dir = write_checkerboard_project(tmp_path, n_frames=N_FRAMES)
    _write_run(project_dir, "r1", 1.0)
    win = MainWindow()
    win._session.open_project(project_dir)
    for i, kind in enumerate((SceneType.ETA_MAP, SceneType.RMS, SceneType.ETA_MAP)):
        win._session.add_scene(
            SceneSpec(
                id=f"s{i}",
                name=f"Scene {i}",
                type=kind,
                run_id="r1",
                frame_indices=list(range(N_FRAMES)),
            )
        )
    win._sim_tree.populate_scenes(win._session.scenes)
    yield win
    win._session.save()
    win.close()


def _show(window, scene_id: str) -> None:
    window._sim_tree.setCurrentItem(window._sim_tree.find_scene_item(scene_id))


def _shown(window) -> tuple[str | None, str]:
    return window._current_scene_id, window._scene_container.export_context()["title"]


def test_saving_a_scene_keeps_the_same_scene_and_frame_on_display(window) -> None:
    _show(window, "s0")
    window._scene_container._stack.currentWidget()._slider.setValue(2)
    announced = []
    window._sim_tree.node_selected.connect(announced.append)

    window._scene_coord.persist_scene(window._scene_coord.current_scene_spec())

    assert announced == []
    assert window._sim_tree.currentItem() is window._sim_tree.find_scene_item("s0")
    assert _shown(window) == ("s0", "Scene 0")
    assert window._scene_container.export_context()["frame_idx"] == 2


def test_applied_visualization_settings_go_to_the_shown_scene(window) -> None:
    _show(window, "s1")
    view = window._scene_container._stack.currentWidget()
    window._scene_coord.on_viz_apply({"title": "Mean square"})

    assert window._current_scene_id == "s1"
    assert window._scene_container._stack.currentWidget() is view
    assert view.export_context()["title"].startswith("Mean square")
    titles = {spec.id: (spec.viz_params or {}).get("title") for spec in window._session.scenes}
    assert titles["s1"] == "Mean square"
    assert not titles["s0"] and not titles["s2"]


def test_finished_run_refreshes_the_shown_scene(window, monkeypatch) -> None:
    _show(window, "s0")
    loaded = []
    monkeypatch.setattr(
        window._scene_container, "show_scene", lambda spec, *_a, **_k: loaded.append(spec.id)
    )
    _write_run(window._session.project_path, "r1", 5.0)
    window._on_run_finished("r1")

    assert loaded == ["s0"]
    assert window._center_stack.currentWidget() is window._scene_container


def test_finished_run_shows_the_preview_when_no_scene_is_open(window) -> None:
    window._sim_tree.select_frame(1)
    window._on_run_finished("r1")
    assert window._center_stack.currentWidget() is window._preview


def test_automatic_scenes_follow_the_frames_of_a_repeated_run(window) -> None:
    window._on_run_finished("r1")
    _write_run(window._session.project_path, "r1", 1.0, n_frames=2)
    window._on_run_finished("r1")

    scenes = {spec.id: spec for spec in window._session.scenes}
    assert scenes["sample-eta-r1"].frame_indices == [0, 1]
    assert scenes["s0"].frame_indices == list(range(N_FRAMES))


def test_deleting_the_shown_scene_opens_no_other_scene(window) -> None:
    _show(window, "s1")
    window._scene_coord.on_delete_scene_requested("s1")

    assert window._current_scene_id is None
    assert window._center_stack.currentWidget() is window._welcome
    assert [spec.id for spec in window._session.scenes if spec.id == "s1"] == []


def test_leaving_a_scene_for_a_frame_forgets_the_scene(window) -> None:
    _show(window, "s0")
    window._sim_tree.select_frame(1)
    assert window._current_scene_id is None


def test_scene_without_a_run_uses_the_newest_results(window) -> None:
    from openfcd.gui.controllers.run_result_loader import latest_run_with_results

    project_dir = window._session.project_path
    _write_run(project_dir, "a-newer", 2.0)
    (project_dir / "runs" / "z-empty").mkdir()
    os.utime(project_dir / "runs" / "r1" / "results.h5", (1000, 1000))
    assert latest_run_with_results(project_dir) == "a-newer"


def test_scene_count_in_the_tree_follows_the_scenes(window) -> None:
    scenes = [spec for spec in window._session.scenes if spec.id == "s0"]
    window._sim_tree.populate_scenes(scenes)
    assert window._sim_tree.find_scene_item("s0").parent().text(0) == "Scenes (1)"


def test_body_drawn_for_the_whole_project_is_shown_on_every_frame(window) -> None:
    window._session.annotation.polygons = [
        PolygonData(vertices=[[40, 40], [40, 60], [60, 60], [60, 40]])
    ]
    window._current_frame_idx = 1
    window._refresh_current_annotation_overlay()
    assert window._properties.image_properties_panel._mask_status.text() == "Body Box: 4 pts"


def test_automatic_limits_do_not_show_the_previous_value(qapp) -> None:
    panel = VizSettingsPanel()
    panel.load_viz_params("rms", {"vmax": 2.0})
    panel.load_viz_params("eta_map", {})
    assert (panel._vmin.text(), panel._vmax.text()) == ("", "")
