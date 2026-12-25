from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import h5py

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_scene_container_construction_defers_matplotlib_import() -> None:
    """Main-window startup should not build matplotlib-backed result scenes early."""

    code = """
import os
import sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
from openfcd.gui.scenes.scene_container import SceneContainer
c = SceneContainer()
print("matplotlib" in sys.modules)
print(c._eta_map_view is None, c._profile_view is None, c._rms_view is None)
c.close()
"""
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout.splitlines() == ["False", "True True True"]


def _images_parent(tree):
    from openfcd.gui.panels.sim_tree import ROLE_NODE_TYPE, NodeType

    root = tree.topLevelItem(0)
    assert root is not None
    for index in range(root.childCount()):
        item = root.child(index)
        if item.data(0, ROLE_NODE_TYPE) == NodeType.IMAGES:
            return item
    raise AssertionError("Images parent not found")


def test_large_completed_project_open_is_metadata_only(qapp, tmp_path: Path, monkeypatch) -> None:
    """Opening a large completed project must not eagerly read eta arrays."""
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    frame_count = 4105
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for index in range(frame_count):
        (frames_dir / f"frame_{index:06d}.png").touch()

    project_dir = tmp_path / "large.ofcd"
    store = FileSessionStore.new(project_dir, "large")
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "frame_*.png"
    # Skip the first-import picker; this path exercises normal project reopen.
    store.project.reference.source = "frame_000000.png"
    store._last_run_id = "run-1"
    store.save()

    run_dir = project_dir / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    with h5py.File(run_dir / "results.h5", "w") as h5:
        frames_group = h5.require_group("batches/default/frames")
        for index in range(frame_count):
            frames_group.require_group(str(index))

    forbidden_reads: list[str] = []

    def _forbid_array_read(name: str):
        def _raise(*_args, **_kwargs):
            forbidden_reads.append(name)
            raise AssertionError(f"{name} should not run during project-open restore")

        return _raise

    monkeypatch.setattr(HDF5ResultStore, "read_summary", _forbid_array_read("read_summary"))
    monkeypatch.setattr(HDF5ResultStore, "read_frame", _forbid_array_read("read_frame"))
    monkeypatch.setattr(HDF5ResultStore, "read_stack", _forbid_array_read("read_stack"))

    requested_frames: list[tuple[int, int]] = []

    def _record_eta_request(self, slider_idx: int, frame_idx: int) -> None:
        requested_frames.append((int(slider_idx), int(frame_idx)))

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", _record_eta_request)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()

    images = _images_parent(window._sim_tree)
    assert images.childCount() == 1
    assert "Expand to load 4105 frames" in images.child(0).text(0)
    assert window._sim_tree._frame_items_by_index == {}

    assert [scene.id for scene in window._session.scenes] == [
        "sample-eta-run-1",
        "auto-eta-map",
        "auto-rms-map",
    ]
    assert window._current_scene_id == "sample-eta-run-1"
    current = window._sim_tree.currentItem()
    assert current is not None
    assert current.text(0) == "η Samples — run-1"
    sample = window._session.scenes[0]
    assert len(sample.frame_indices) == 24
    assert sample.frame_indices[0] == 0
    assert sample.frame_indices[-1] == 4104
    assert requested_frames == [(0, 0)]
    assert forbidden_reads == []


def test_project_open_resets_previous_scene_before_result_restore(
    qapp, tmp_path: Path, monkeypatch
) -> None:
    """A stale scene selection from the previous project must not hide results."""
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.store import FileSessionStore

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for index in range(3):
        (frames_dir / f"frame_{index:06d}.png").touch()

    project_dir = tmp_path / "completed.ofcd"
    store = FileSessionStore.new(project_dir, "completed")
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "frame_*.png"
    store.project.reference.source = "frame_000000.png"
    store._last_run_id = "run-1"
    store.save()

    run_dir = project_dir / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    with h5py.File(run_dir / "results.h5", "w") as h5:
        frames_group = h5.require_group("batches/default/frames")
        for index in range(3):
            frames_group.require_group(str(index))

    requested_frames: list[tuple[int, int]] = []

    def _record_eta_request(self, slider_idx: int, frame_idx: int) -> None:
        requested_frames.append((int(slider_idx), int(frame_idx)))

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", _record_eta_request)

    window = MainWindow()
    window._current_scene_id = "scene-from-previous-project"
    window._scene_slider_pos = {"scene-from-previous-project": 7}

    window._session.open_project(project_dir)
    qapp.processEvents()

    assert window._current_scene_id == "sample-eta-run-1"
    assert window._scene_slider_pos == {}
    current = window._sim_tree.currentItem()
    assert current is not None
    assert current.text(0) == "η Samples — run-1"
    assert requested_frames == [(0, 0)]
