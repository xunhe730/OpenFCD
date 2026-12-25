"""An exported map shows the same data, limits, colors and labels as the scene view."""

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
from openfcd.gui.scenes.scene_container import SceneContainer
from openfcd.io.result import HDF5ResultStore
from openfcd.io.scene import SceneSpec, SceneType


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def container(qapp):
    widget = SceneContainer()
    yield widget
    widget.close()


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate() and time.perf_counter() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert predicate()


def _write_run(project, n_frames: int = 4) -> None:
    run_dir = project / "runs" / "run-a"
    run_dir.mkdir(parents=True)
    rng = np.random.default_rng(1)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for idx in range(n_frames):
            eta = rng.normal(0.0, idx + 1.0, size=(12, 16))
            eta[0, :] = np.nan
            store.write_frame("default", idx, eta, {"status": "ok"})
        store.write_batch("default", {"eta_rms": np.full((12, 16), 99.0)}, {})


def _export(project, container, spec):
    """Render through the export path: viz parameters and context pass through JSON."""
    params = {**spec.viz_params, **container.export_context(), "layout_mode": "export"}
    viz = SimpleNamespace(**json.loads(json.dumps(params)))
    figure_id = "rms_map" if spec.type == SceneType.RMS else "eta_heatmap"
    with HDF5ResultStore.open(project / "runs" / "run-a" / "results.h5", "r") as store:
        return RENDERERS[figure_id].render(store, "default", viz)


def _assert_same_map(fig, view) -> None:
    exported = fig.axes[0].images[0]
    shown = view._eta_map._im
    np.testing.assert_array_equal(exported.get_array(), shown.get_array())
    assert exported.get_clim() == shown.get_clim()
    assert exported.get_cmap().name == shown.get_cmap().name
    assert fig.axes[0].get_title() == view._title.text()


@pytest.mark.parametrize(
    "viz_params",
    [{}, {"vmin": "-0.5", "vmax": 2.0, "cmap": "viridis", "title": "Wake", "colorbar": "none"}],
)
def test_eta_export_matches_view(tmp_path, container, viz_params) -> None:
    _write_run(tmp_path)
    spec = SceneSpec(
        id="eta",
        name="Wake height",
        type=SceneType.ETA_MAP,
        frame_indices=[1, 3],
        run_id="run-a",
        viz_params=viz_params,
    )
    container.show_scene(spec, tmp_path, 1)
    view = container._eta_map_view
    _wait_for(lambda: view._eta_map._im is not None)

    fig = _export(tmp_path, container, spec)
    try:
        assert container.export_context()["frame_idx"] == 3
        _assert_same_map(fig, view)
        assert len(fig.axes) == (1 if viz_params.get("colorbar") == "none" else 2)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "viz_params", [{}, {"vmin": 0.5, "vmax": "3", "cmap": "viridis", "title": "Wake RMS"}]
)
def test_rms_export_matches_view_for_some_frames(tmp_path, container, viz_params) -> None:
    _write_run(tmp_path)
    spec = SceneSpec(
        id="rms",
        name="Wake",
        type=SceneType.RMS,
        frame_indices=[1, 2],
        run_id="run-a",
        viz_params=viz_params,
    )
    container.show_scene(spec, tmp_path)
    view = container._rms_view
    _wait_for(lambda: view._cached_rms is not None)

    fig = _export(tmp_path, container, spec)
    try:
        _assert_same_map(fig, view)
    finally:
        plt.close(fig)


def test_reloading_the_shown_scene_keeps_the_frame(tmp_path, container) -> None:
    _write_run(tmp_path)
    spec = SceneSpec(
        id="eta", name="eta", type=SceneType.ETA_MAP, frame_indices=[0, 1, 2], run_id="run-a"
    )
    container.show_scene(spec, tmp_path)
    container._eta_map_view._slider.setValue(2)

    container.show_scene(spec, tmp_path, None)

    assert container.export_context()["frame_idx"] == 2


def test_eta_export_of_a_missing_frame_fails(tmp_path) -> None:
    _write_run(tmp_path, n_frames=1)
    with HDF5ResultStore.open(tmp_path / "runs" / "run-a" / "results.h5", "r") as store:
        with pytest.raises(ValueError, match="Frame 7"):
            RENDERERS["eta_heatmap"].render(store, "default", SimpleNamespace(frame_idx=7))


def test_sample_grid_with_one_frame(tmp_path) -> None:
    _write_run(tmp_path, n_frames=1)
    with HDF5ResultStore.open(tmp_path / "runs" / "run-a" / "results.h5", "r") as store:
        fig = RENDERERS["sample_grid"].render(store, "default", None)
    try:
        assert [axis.get_title() for axis in fig.axes] == ["#0", "", ""]
    finally:
        plt.close(fig)
