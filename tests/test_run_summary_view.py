from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _tree_child_by_prefix(parent, prefix: str):
    for index in range(parent.childCount()):
        child = parent.child(index)
        if child.text(0).startswith(prefix):
            return child
    raise AssertionError(f"{prefix!r} child not found")


def test_open_project_populates_runs_and_click_shows_summary(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_summary.ofcd"
    store = FileSessionStore.new(project_dir, "run-summary")
    store.record_run(
        "run-a",
        {
            "status": "success",
            "duration_s": 72.4,
            "execution_backend": "cpu_serial",
            "result_storage_dtype": "float32",
            "result_storage_compression": "gzip",
            "result_storage_compression_level": 1,
        },
    )
    store.close()

    run_dir = project_dir / "runs" / "run-a"
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as result:
        for frame_id in [0, 1, 2]:
            result.write_frame(
                "default",
                frame_id,
                np.zeros((2, 2), dtype=np.float32),
                {"status": "ok"},
            )

    forbidden_reads: list[str] = []

    def _forbid_array_read(name: str):
        def _raise(*_args, **_kwargs):
            forbidden_reads.append(name)
            raise AssertionError(f"{name} should not run for run-summary metadata")

        return _raise

    monkeypatch.setattr(HDF5ResultStore, "read_summary", _forbid_array_read("read_summary"))
    monkeypatch.setattr(HDF5ResultStore, "read_frame", _forbid_array_read("read_frame"))
    monkeypatch.setattr(HDF5ResultStore, "read_stack", _forbid_array_read("read_stack"))
    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", lambda *_args, **_kwargs: None)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()

    root = window._sim_tree.topLevelItem(0)
    runs_parent = _tree_child_by_prefix(root, "Runs")
    assert runs_parent.text(0) == "Runs (1)"
    run_item = runs_parent.child(0)
    assert run_item.text(0) == "run-a"

    window._sim_tree.setCurrentItem(run_item)
    qapp.processEvents()

    panel = window._properties.run_summary_panel
    assert panel._status.text() == "success"
    assert panel._frames.text() == "3"
    assert panel._duration.text() == "1m 12s"
    assert "Run run-a: success, 3 frames" in window._status_bar._items[1]
    assert "Result file:" in window._welcome.text()
    assert forbidden_reads == []


def test_delete_selected_run_repairs_tree_and_loaded_result_state(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from PyQt6.QtWidgets import QMessageBox

    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_delete.ofcd"
    store = FileSessionStore.new(project_dir, "run-delete")
    for run_id in ("run-a", "run-b"):
        store.record_run(run_id, {"status": "success"})
        with HDF5ResultStore.open(
            project_dir / "runs" / run_id / "results.h5",
            "w",
            storage_dtype="float32",
        ) as result:
            result.write_frame(
                "default",
                0,
                np.zeros((2, 2), dtype=np.float32),
                {"status": "ok"},
            )
    store.close()

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", lambda *_a, **_k: None)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_a, **_k: QMessageBox.StandardButton.Yes,
    )

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()
    assert window._loaded_run_id == "run-b"

    window._on_delete_runs(["run-b"])

    assert not (project_dir / "runs" / "run-b").exists()
    assert (project_dir / "runs" / "run-a").is_dir()
    assert window._session.last_run_id == "run-a"
    assert window._loaded_run_id is None
    assert window._run_eta_frames is None

    root = window._sim_tree.topLevelItem(0)
    runs_parent = _tree_child_by_prefix(root, "Runs")
    assert runs_parent.text(0) == "Runs (1)"
    assert runs_parent.child(0).text(0) == "run-a"


def test_run_summary_qc_button_computes_summary(qapp, tmp_path: Path, monkeypatch) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_qc.ofcd"
    store = FileSessionStore.new(project_dir, "run-qc")
    store.record_run("run-qc", {"status": "success"})
    store.close()

    run_dir = project_dir / "runs" / "run-qc"
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as result:
        for frame_id, value in enumerate([1.0, 2.0, 3.0]):
            result.write_frame(
                "default",
                frame_id,
                np.full((2, 2), value, dtype=np.float32),
                {"status": "ok", "invalid_ratio": 0.0, "qc_verdict": "PASS"},
            )

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", lambda *_args, **_kwargs: None)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()

    root = window._sim_tree.topLevelItem(0)
    runs_parent = _tree_child_by_prefix(root, "Runs")
    window._sim_tree.setCurrentItem(runs_parent.child(0))
    qapp.processEvents()

    panel = window._properties.run_summary_panel
    panel._qc_button.click()

    deadline = time.monotonic() + 5.0
    while panel._qc_status.text() != "Done" and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert panel._qc_status.text() == "Done"
    assert panel._qc_verdicts.text() == "3/0/0"
    assert panel._qc_sample.text() == "all 3 frames"
    assert "2.16" in panel._qc_noise.text()
    assert "QC summary: run-qc, exact, 3 frames" in window._status_bar._items[1]

    cache_path = run_dir / "qc_summary.json"
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert payload["schema"] == "openfcd.run_qc_summary.v1"
    assert payload["run_id"] == "run-qc"
    assert payload["summary"]["frame_count"] == 3

    window._sim_tree.setCurrentItem(root)
    qapp.processEvents()
    panel.clear_qc_summary()
    assert panel._qc_status.text() == "Not computed"

    window._sim_tree.setCurrentItem(runs_parent.child(0))
    qapp.processEvents()

    assert panel._qc_status.text() == "Cached"
    assert panel._qc_verdicts.text() == "3/0/0"
    assert panel._qc_sample.text() == "all 3 frames (cached)"


def test_run_summary_scene_buttons_jump_to_existing_scenes(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_scene_jump.ofcd"
    store = FileSessionStore.new(project_dir, "run-scene-jump")
    store.record_run("run-jump", {"status": "success"})
    store.add_scene(
        SceneSpec(
            id="eta-scene",
            name="η Map — run",
            type=SceneType.ETA_MAP,
            frame_indices=[0],
            run_id="run-jump",
        )
    )
    store.add_scene(
        SceneSpec(
            id="rms-scene",
            name="RMS — run",
            type=SceneType.RMS,
            frame_indices=[0],
            run_id="run-jump",
        )
    )
    store.save()
    store.close()

    run_dir = project_dir / "runs" / "run-jump"
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as result:
        result.write_frame("default", 0, np.zeros((2, 2), dtype=np.float32), {"status": "ok"})

    requested_eta: list[tuple[int, int]] = []

    def _record_eta_request(self, slider_idx: int, frame_idx: int) -> None:
        requested_eta.append((int(slider_idx), int(frame_idx)))

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", _record_eta_request)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()
    requested_eta.clear()

    root = window._sim_tree.topLevelItem(0)
    runs_parent = _tree_child_by_prefix(root, "Runs")
    window._sim_tree.setCurrentItem(runs_parent.child(0))
    qapp.processEvents()

    panel = window._properties.run_summary_panel
    panel._view_eta_button.click()
    qapp.processEvents()

    assert window._current_scene_id == "eta-scene"
    assert window._sim_tree.currentItem().text(0) == "η Map — run"
    assert window._status_bar._items == ["Ready", "Showing results: η Map — run"]
    assert requested_eta == [(0, 0)]

    window._sim_tree.setCurrentItem(runs_parent.child(0))
    qapp.processEvents()
    panel._view_rms_button.click()
    qapp.processEvents()

    assert window._current_scene_id == "rms-scene"
    assert window._sim_tree.currentItem().text(0) == "RMS — run"
    assert window._status_bar._items == ["Ready", "Showing results: RMS — run"]


def test_open_project_adds_result_scenes_when_unrelated_scenes_exist(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_scene_recovery.ofcd"
    store = FileSessionStore.new(project_dir, "run-scene-recovery")
    store.record_run("run-recovery", {"status": "success"})
    store.add_scene(
        SceneSpec(
            id="legacy-eta",
            name="Legacy η Scene",
            type=SceneType.ETA_MAP,
            frame_indices=[999],
            run_id=None,
        )
    )
    store.save()
    store.close()

    run_dir = project_dir / "runs" / "run-recovery"
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as result:
        for frame_id in [0, 1, 2]:
            result.write_frame(
                "default",
                frame_id,
                np.zeros((2, 2), dtype=np.float32),
                {"status": "ok"},
            )

    requested_eta: list[tuple[int, int]] = []

    def _record_eta_request(self, slider_idx: int, frame_idx: int) -> None:
        requested_eta.append((int(slider_idx), int(frame_idx)))

    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", _record_eta_request)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()

    by_id = {spec.id: spec for spec in window._session.scenes}
    assert set(by_id) == {
        "legacy-eta",
        "sample-eta-run-recovery",
        "auto-eta-map",
        "auto-rms-map",
    }
    assert by_id["sample-eta-run-recovery"].run_id == "run-recovery"
    assert by_id["auto-eta-map"].run_id == "run-recovery"
    assert by_id["auto-rms-map"].run_id == "run-recovery"
    assert by_id["sample-eta-run-recovery"].frame_indices == [0, 1, 2]
    assert by_id["auto-eta-map"].frame_indices == [0, 1, 2]

    assert window._current_scene_id == "sample-eta-run-recovery"
    assert window._sim_tree.currentItem().text(0) == "η Samples — run-recovery"
    assert requested_eta == [(0, 0)]


def test_run_summary_eta_samples_creates_small_scene_without_array_scan(
    qapp,
    tmp_path: Path,
    monkeypatch,
) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneType
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "run_eta_samples.ofcd"
    store = FileSessionStore.new(project_dir, "run-eta-samples")
    store.record_run("run-samples", {"status": "success"})
    store.close()

    run_dir = project_dir / "runs" / "run-samples"
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as result:
        for frame_id in range(100):
            result.write_frame(
                "default",
                frame_id,
                np.zeros((2, 2), dtype=np.float32),
                {"status": "ok"},
            )

    forbidden_reads: list[str] = []

    def _forbid_array_read(name: str):
        def _raise(*_args, **_kwargs):
            forbidden_reads.append(name)
            raise AssertionError(f"{name} should not run when creating sampled scene")

        return _raise

    monkeypatch.setattr(HDF5ResultStore, "read_frame", _forbid_array_read("read_frame"))
    monkeypatch.setattr(HDF5ResultStore, "read_stack", _forbid_array_read("read_stack"))
    monkeypatch.setattr(EtaMapSceneView, "_request_eta_frame", lambda *_args, **_kwargs: None)

    window = MainWindow()
    window._session.open_project(project_dir)
    qapp.processEvents()
    assert forbidden_reads == []

    root = window._sim_tree.topLevelItem(0)
    runs_parent = _tree_child_by_prefix(root, "Runs")
    window._sim_tree.setCurrentItem(runs_parent.child(0))
    qapp.processEvents()

    panel = window._properties.run_summary_panel
    panel._view_eta_samples_button.click()
    qapp.processEvents()

    specs = {spec.id: spec for spec in window._session.scenes}
    sample = specs["sample-eta-run-samples"]
    assert sample.name == "η Samples — run-samples"
    assert sample.type == SceneType.ETA_MAP
    assert sample.run_id == "run-samples"
    assert len(sample.frame_indices) == 24
    assert sample.frame_indices[0] == 0
    assert sample.frame_indices[-1] == 99
    assert sample.frame_indices == sorted(set(sample.frame_indices))
    assert window._current_scene_id == "sample-eta-run-samples"
    assert "Showing sampled η" in window._status_bar._items[1]
    assert forbidden_reads == []

    panel._view_eta_samples_button.click()
    qapp.processEvents()

    assert [spec.id for spec in window._session.scenes].count("sample-eta-run-samples") == 1
