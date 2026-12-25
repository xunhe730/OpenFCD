"""Integration tests for session state restoration on project re-open.

Covers:
- ImagePickerDialog skipped when reference.source is already set (re-open)
- ImagePickerDialog shown for fresh project (no reference.source)
- Stale last_run_id self-heal (missing results.h5 cleared and saved)
- Run pointer restored on re-open; eta_mean is read only when results are loaded
- Graceful no-op when project has no runs
- Re-import Frames action blocked with QMessageBox.warning when run is active
"""

from __future__ import annotations

# Must be set before any PyQt6 import so the offscreen platform is available.
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from PyQt6.QtWidgets import QApplication, QDialog

from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore

# Module-level QApplication — must stay referenced for the full module lifetime
# so Qt does not SIGABRT when creating QMainWindow.
_QT_APP: QApplication | None = None


def _ensure_app() -> QApplication:
    """Return (or create) a single QApplication pinned to the module lifetime."""
    global _QT_APP
    _QT_APP = QApplication.instance() or QApplication([])
    return _QT_APP


# Helpers


def _make_project(tmp_path: Path, name: str = "test_proj") -> tuple[Path, FileSessionStore]:
    """Create a minimal .ofcd project; return (project_dir, store)."""
    project_dir = tmp_path / f"{name}.ofcd"
    store = FileSessionStore.new(project_dir, name)
    return project_dir, store


def _make_results_h5(
    project_dir: Path,
    run_id: str,
    eta_shape: tuple[int, int] = (8, 10),
    frame_ids: list[int] | None = None,
) -> Path:
    """Write a minimal results.h5 with eta_mean for the given run_id."""
    run_dir = project_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.h5"
    eta = np.zeros(eta_shape, dtype=np.float64)
    rs = HDF5ResultStore.open(results_path, "w")
    for frame_id in frame_ids or []:
        rs.write_frame(
            "default",
            int(frame_id),
            np.full(eta_shape, frame_id, dtype=np.float64),
            {"status": "ok"},
        )
    rs.write_batch("batch_0", data={"eta_mean": eta}, meta={"status": "ok"})
    rs.close()
    return results_path


def _make_mainwindow():
    """Instantiate MainWindow; keeps the QApplication reference alive."""
    _ensure_app()  # creates and pins _QT_APP if not already done
    from openfcd.gui.mainwindow import MainWindow

    return MainWindow()


# Picker skip / show on re-open


def test_reopen_skips_image_picker_when_reference_set(monkeypatch, tmp_path) -> None:
    """Opening a project with reference.source already set must not construct ImagePickerDialog."""
    project_dir, store = _make_project(tmp_path, "skip_picker")
    proj = store.project
    proj.data.frames_dir = str(tmp_path / "frames")
    proj.reference.source = "frame_0001.jpg"
    store.save()

    monkeypatch.setattr(
        "openfcd.io.image.scan_frames",
        lambda frames_dir, pattern: [Path(frames_dir) / "frame_0001.jpg"],
    )

    picker_inits: list[bool] = []

    import openfcd.gui.dialogs.image_picker as picker_mod

    def _init_raises(self, *args, **kwargs):
        picker_inits.append(True)
        raise AssertionError("ImagePickerDialog instantiated — should have been skipped!")

    monkeypatch.setattr(picker_mod.ImagePickerDialog, "__init__", _init_raises)

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    assert len(picker_inits) == 0, (
        "ImagePickerDialog was created despite reference.source being set"
    )


def test_reopen_shows_picker_for_new_project(monkeypatch, tmp_path) -> None:
    """Opening a fresh project (no reference.source) must construct ImagePickerDialog."""
    project_dir, store = _make_project(tmp_path, "show_picker")
    proj = store.project
    proj.data.frames_dir = str(tmp_path / "frames")
    proj.reference.source = ""
    store.save()

    monkeypatch.setattr(
        "openfcd.io.image.scan_frames",
        lambda frames_dir, pattern: [Path(frames_dir) / "frame_0001.jpg"],
    )

    import openfcd.gui.dialogs.image_picker as picker_mod

    init_calls: list[bool] = []

    class _FakePicker:
        DialogCode = QDialog.DialogCode

        def __init__(self, parent=None, frames=None, **kwargs):
            init_calls.append(True)
            self.selected_frames = frames or []
            self.auto_ref_enabled = False
            self.auto_ref_reducer = "mean"

        def run_dialog(self) -> QDialog.DialogCode:
            return QDialog.DialogCode.Rejected

        # MainWindow calls picker.exec().
        exec = run_dialog  # type: ignore[assignment]

    monkeypatch.setattr(picker_mod, "ImagePickerDialog", _FakePicker)

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    assert len(init_calls) > 0, "ImagePickerDialog was NOT shown for a fresh project"


# Stale last_run_id self-heal


def test_stale_last_run_id_self_heal(monkeypatch, tmp_path) -> None:
    """If last_run_id points to a missing results.h5, clear it and save — no error raised."""
    project_dir, store = _make_project(tmp_path, "selfheal")
    store._last_run_id = "ghost-run"
    store.save()
    # Deliberately do not create runs/ghost-run/results.h5

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))  # must not raise

    # In-memory state cleared
    assert mw._session.last_run_id is None

    # Persisted to disk
    session_json = json.loads((project_dir / "session.json").read_text())
    assert session_json.get("ui_state", {}).get("last_run_id") is None


# run pointer auto-restore


def test_run_pointer_restored_on_reopen_without_eager_eta_mean(monkeypatch, tmp_path) -> None:
    """Re-opening a completed run restores the pointer without reading eta_mean."""
    project_dir, store = _make_project(tmp_path, "with_run")
    eta_shape = (8, 10)
    _make_results_h5(project_dir, "r1", eta_shape)
    store._last_run_id = "r1"
    store.save()

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    assert mw._session.last_run_id == "r1"
    assert mw._run_eta_mean is None

    mw._load_run_results("r1")
    assert mw._run_eta_mean is not None
    assert mw._run_eta_mean.shape == eta_shape


def test_reopen_completed_run_without_scenes_adds_default_result_scenes(
    monkeypatch,
    tmp_path,
) -> None:
    """A valid CLI run with no scenes should still expose result entry points."""
    project_dir, store = _make_project(tmp_path, "with_run_no_scenes")
    _make_results_h5(project_dir, "r1", frame_ids=[0, 2, 4])
    store._last_run_id = "r1"
    store.save()

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    scenes = mw._session.scenes
    assert [s.id for s in scenes] == ["sample-eta-r1", "auto-eta-map", "auto-rms-map"]
    assert [s.type.value for s in scenes] == ["eta_map", "eta_map", "rms"]
    assert all(s.run_id == "r1" for s in scenes)
    assert all(s.frame_indices == [0, 2, 4] for s in scenes)
    assert mw._run_eta_mean is None
    assert (project_dir / "scenes" / "sample-eta-r1.json").exists()
    assert (project_dir / "scenes" / "auto-eta-map.json").exists()
    assert (project_dir / "scenes" / "auto-rms-map.json").exists()


def test_latest_run_restored_when_cli_did_not_persist_last_run(monkeypatch, tmp_path) -> None:
    """Results with no session pointer are recovered without reading eta arrays."""
    project_dir, store = _make_project(tmp_path, "legacy_cli_run")
    eta_shape = (8, 10)
    _make_results_h5(project_dir, "pku-batch", eta_shape)
    store.record_run("pku-batch", {"status": "success"})
    store.last_run_id = None
    store.save()

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    assert mw._session.last_run_id == "pku-batch"
    assert mw._run_eta_mean is None

    mw._load_run_results("pku-batch")
    assert mw._run_eta_mean is not None
    assert mw._run_eta_mean.shape == eta_shape


def test_no_run_graceful(monkeypatch, tmp_path) -> None:
    """Re-opening a project with no runs is a no-op: no error, _run_eta_mean stays None."""
    project_dir, store = _make_project(tmp_path, "no_run")
    store.save()

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))  # must not raise

    assert mw._run_eta_mean is None


# Re-import blocked during active run


def test_reimport_blocked_during_run(monkeypatch, tmp_path) -> None:
    """_on_reimport_frames shows QMessageBox.warning and does not open the picker when run active."""
    project_dir, store = _make_project(tmp_path, "blocked")
    proj = store.project
    proj.reference.source = "frame_0001.jpg"
    store.save()

    monkeypatch.setattr("openfcd.io.image.scan_frames", lambda *a, **kw: [])

    mw = _make_mainwindow()
    mw._session.open_project(str(project_dir))

    # Simulate an active run
    mock_run_ctrl = MagicMock()
    mock_run_ctrl.is_running = True
    mw._run_ctrl = mock_run_ctrl

    # Capture QMessageBox.warning calls
    warning_calls: list[tuple] = []
    import openfcd.gui.mainwindow as mw_mod

    monkeypatch.setattr(
        mw_mod.QMessageBox,
        "warning",
        staticmethod(lambda *args, **kwargs: warning_calls.append(args)),
    )

    # Picker must not be shown
    picker_inits: list[bool] = []
    import openfcd.gui.dialogs.image_picker as picker_mod

    monkeypatch.setattr(
        picker_mod.ImagePickerDialog,
        "__init__",
        lambda self, *args, **kwargs: picker_inits.append(True),
    )

    mw._on_reimport_frames()

    assert len(warning_calls) > 0, "QMessageBox.warning was NOT called when run was active"
    assert len(picker_inits) == 0, "ImagePickerDialog was shown despite active run"
