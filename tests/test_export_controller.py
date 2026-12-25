from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/openfcd-matplotlib")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_for(predicate, timeout: float = 30.0) -> None:
    app = QApplication.instance() or QApplication([])
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


class _FakeStatusBar:
    def __init__(self) -> None:
        self.items: list[list[str]] = []

    def set_items(self, items) -> None:
        self.items.append(list(items))


class _FakeSceneCoord:
    def __init__(self, spec) -> None:
        self._spec = spec
        self.persisted = []

    def current_scene_spec(self):
        return self._spec

    def persist_scene(self, spec) -> None:
        self.persisted.append(spec)


class _FakeStack:
    def __init__(self) -> None:
        self.current = None

    def setCurrentWidget(self, widget) -> None:
        self.current = widget


class _FakeMain(QObject):
    def __init__(self, project_path: Path, spec) -> None:
        super().__init__()
        self._session = SimpleNamespace(project_path=project_path)
        self._prefs = SimpleNamespace(
            last_export_dir="",
            last_project_dir=str(project_path),
        )
        self._scene_coord = _FakeSceneCoord(spec)
        self._scene_container = SimpleNamespace(export_context=lambda: {})
        self._status_bar = _FakeStatusBar()
        self._center_stack = _FakeStack()
        self._current_scene_id = spec.id


def test_scene_render_export_runs_off_gui_thread(monkeypatch, tmp_path, qapp):
    from openfcd.gui.controllers.export_controller import ExportController
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-export"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        store.write_batch("default", {"eta_rms": np.ones((8, 8))}, {})

    spec = SceneSpec(
        id="rms",
        name="RMS export",
        type=SceneType.RMS,
        frame_indices=[0, 1],
        run_id="run-export",
    )
    main = _FakeMain(tmp_path, spec)
    exporter = ExportController(main)
    out_path = tmp_path / "rms_export.png"

    from PyQt6.QtWidgets import QFileDialog

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(out_path), "PNG files (*.png)"),
    )

    t0 = time.perf_counter()
    exporter.export_current_scene_rendered("png")
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1
    assert main._status_bar.items[-1] == ["Exporting", out_path.name]

    _wait_for(lambda: exporter._export_worker is None and out_path.exists())

    assert main._status_bar.items[-1] == ["Exported", out_path.name]
    assert main._scene_coord.persisted == [spec]
    assert main._center_stack.current is main._scene_container


@pytest.mark.parametrize(
    ("chosen", "fmt", "saved"),
    [("wave", "pdf", "wave.pdf"), ("wave.v2", "png", "wave.v2.png"), ("a.PNG", "png", "a.PNG")],
)
def test_export_name_gets_the_extension_of_its_format(
    monkeypatch, tmp_path, qapp, chosen, fmt, saved
):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox

    from openfcd.gui.controllers.export_controller import ExportController

    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(tmp_path / chosen), "")
    )
    main = _FakeMain(tmp_path, SimpleNamespace(id="s"))
    exporter = ExportController(main)
    assert exporter._ask_save_path("default", fmt) == tmp_path / saved

    if chosen != saved:
        (tmp_path / saved).write_bytes(b"existing")
        monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.No)
        assert exporter._ask_save_path("default", fmt) is None
