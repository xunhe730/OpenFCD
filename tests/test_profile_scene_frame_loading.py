"""Loading and exporting frames of a profile scene."""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

import matplotlib.pyplot as plt
from PyQt6.QtWidgets import QApplication

import openfcd.gui.renderers  # noqa: F401 - registers the renderers
from openfcd.core.figures import RENDERERS
from openfcd.gui.scenes.profile_scene import ProfileSceneView
from openfcd.io.result import HDF5ResultStore
from openfcd.io.scene import ProfileLine, SceneSpec, SceneType


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(qapp):
    widget = ProfileSceneView()
    yield widget
    if widget._frame_worker is not None:
        widget._frame_worker.wait(3000)
    widget.close()


def _pump(seconds: float) -> None:
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate() and time.perf_counter() < deadline:
        _pump(0.01)
    assert predicate()


def _write_run(project) -> None:
    run_dir = project / "runs" / "run-a"
    run_dir.mkdir(parents=True)
    x = np.linspace(0, 8 * np.pi, 80)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for idx in range(2):
            store.write_frame(
                "default",
                idx,
                np.tile((idx + 1.0) * np.sin(x), (40, 1)),
                {"status": "ok", "pixel_per_mm": 2.0, "frame_path": f"Img{idx}.png"},
            )


def _spec(*, with_lines: bool) -> SceneSpec:
    line = ProfileLine(p0=(20.0, 5.0), p1=(20.0, 75.0))
    return SceneSpec(
        id="p",
        name="profile",
        type=SceneType.PROFILE,
        frame_indices=[0, 1],
        run_id="run-a",
        profile_lines={0: line, 1: line} if with_lines else None,
    )


def _chart_texts(view) -> list[str]:
    return [text.get_text() for axis in view._fig.axes for text in axis.texts]


@pytest.mark.parametrize("with_lines", [True, False], ids=["chart", "annotator"])
def test_unreadable_frame_is_reported_once(tmp_path, monkeypatch, view, with_lines) -> None:
    _write_run(tmp_path)
    reads = []

    def fail(self, batch, frame_id):
        reads.append(frame_id)
        raise OSError("damaged chunk")

    monkeypatch.setattr(HDF5ResultStore, "read_frame", fail)
    view.load(_spec(with_lines=with_lines), tmp_path)
    _wait_for(lambda: bool(reads))
    _pump(0.5)

    assert reads == [0]
    message = "Could not read frame 0: damaged chunk"
    if with_lines:
        assert _chart_texts(view) == [message]
    else:
        assert view._annotator._message == message


def test_profile_export_uses_the_shown_frame(tmp_path, view) -> None:
    _write_run(tmp_path)
    view.set_preferred_frame_pos(1)
    view.load(_spec(with_lines=True), tmp_path)
    _wait_for(lambda: len(view._fig.axes) > 1)

    viz = SimpleNamespace(**json.loads(json.dumps(view.export_context())))
    with HDF5ResultStore.open(tmp_path / "runs" / "run-a" / "results.h5", "r") as store:
        fig = RENDERERS["wavelength_profile"].render(store, "default", viz)
    try:
        exported, shown = fig.axes[0], view._fig.axes[0]
        np.testing.assert_allclose(exported.images[0].get_array(), shown.images[0].get_array())
        assert exported.images[0].get_clim() == shown.images[0].get_clim()
        assert exported.images[0].get_extent() == shown.images[0].get_extent()
        assert exported.get_title() == shown.get_title()
    finally:
        plt.close(fig)


def test_reloading_keeps_a_frame_that_has_a_line(tmp_path, view) -> None:
    _write_run(tmp_path)
    line = ProfileLine(p0=(20.0, 5.0), p1=(20.0, 75.0))
    spec = _spec(with_lines=False).model_copy(update={"profile_lines": {1: line}})
    view.set_preferred_frame_pos(1)
    view.load(spec, tmp_path)

    assert view.export_context()["frame_idx"] == 1
    assert view._mode_stack.currentWidget() is view._chart_widget


def test_export_of_a_frame_without_a_line_fails(tmp_path) -> None:
    _write_run(tmp_path)
    viz = SimpleNamespace(frame_idx=0, profile_line=None, layout_mode="export")
    with HDF5ResultStore.open(tmp_path / "runs" / "run-a" / "results.h5", "r") as store:
        with pytest.raises(ValueError, match="Frame 0 has no profile line"):
            RENDERERS["wavelength_profile"].render(store, "default", viz)
