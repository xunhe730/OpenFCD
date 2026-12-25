import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait_for(predicate, timeout: float = 2.0) -> None:
    app = QApplication.instance() or QApplication([])
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


@pytest.fixture(scope="module")
def eta_map_view(qapp):
    from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView

    w = EtaMapSceneView()
    yield w
    w.close()


@pytest.fixture(scope="module")
def scene_container(qapp):
    from openfcd.gui.scenes.scene_container import SceneContainer

    c = SceneContainer()
    yield c
    c.close()


def test_eta_map_scene_view_loads_without_h5(eta_map_view, tmp_path):
    from openfcd.io.scene import SceneSpec, SceneType

    spec = SceneSpec(id="s1", name="test", type=SceneType.ETA_MAP, frame_indices=[0, 1])
    eta_map_view.load(spec, tmp_path)  # no results.h5 → graceful empty state
    assert eta_map_view._slider.maximum() == 0


def test_eta_map_scene_view_slider_range(eta_map_view, tmp_path):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    # Write a small fake results.h5
    run_dir = tmp_path / "runs" / "run-test"
    run_dir.mkdir(parents=True)
    store = HDF5ResultStore.open(run_dir / "results.h5", "w")
    for i in range(3):
        store.write_frame("default", i, np.ones((8, 8)) * i, {"status": "ok"})
    store.close()

    spec = SceneSpec(
        id="s1",
        name="test",
        type=SceneType.ETA_MAP,
        frame_indices=[0, 1, 2],
        run_id="run-test",
    )
    eta_map_view.load(spec, tmp_path)
    assert eta_map_view._slider.maximum() == 2
    # Widget not shown in offscreen tests; check it is not explicitly hidden
    assert not eta_map_view._slider.isHidden()
    assert eta_map_view._title.text() == "test"
    _wait_for(lambda: list(eta_map_view._eta_cache.keys()) == [0])
    assert list(eta_map_view._eta_cache.keys()) == [0]


def test_eta_map_scene_view_slider_label_shows_result_frame_id(eta_map_view, tmp_path):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-sampled"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for frame_id in [10, 20, 30]:
            store.write_frame(
                "default",
                frame_id,
                np.ones((8, 8)) * frame_id,
                {"status": "ok"},
            )

    spec = SceneSpec(
        id="sample",
        name="sample",
        type=SceneType.ETA_MAP,
        frame_indices=[10, 20, 30],
        run_id="run-sampled",
    )
    eta_map_view.load(spec, tmp_path)

    assert eta_map_view._slider_lbl.text() == "frame 1/3 · result #10"
    eta_map_view._show_frame(2)
    assert eta_map_view._slider_lbl.text() == "frame 3/3 · result #30"


def test_eta_map_scene_view_slider_label_marks_missing_frame(eta_map_view, tmp_path):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-missing"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        store.write_frame("default", 10, np.ones((8, 8)), {"status": "ok"})

    spec = SceneSpec(
        id="missing",
        name="missing",
        type=SceneType.ETA_MAP,
        frame_indices=[10, 99],
        run_id="run-missing",
    )
    eta_map_view.load(spec, tmp_path)

    eta_map_view._show_frame(1)

    assert eta_map_view._slider_lbl.text() == "frame 2/2 · result #99 missing"


def test_eta_map_scene_view_applies_viz_colorbar(eta_map_view, tmp_path):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-test"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        arr = np.full((20, 30), np.nan)
        arr[5:15, 8:18] = np.arange(100, dtype=float).reshape(10, 10)
        store.write_frame("default", 0, arr, {"status": "ok"})

    spec = SceneSpec(
        id="s2",
        name="η Map 2",
        type=SceneType.ETA_MAP,
        frame_indices=[0],
        run_id="run-test",
        viz_params={"colorbar": "none", "title": "Wake"},
    )
    eta_map_view.load(spec, tmp_path)
    _wait_for(lambda: eta_map_view._eta_map._im is not None)

    assert eta_map_view._title.text() == "Wake"
    assert eta_map_view._eta_map._cb is None
    rendered = eta_map_view._eta_map._ax.images[0].get_array()
    assert rendered.shape == (20, 30)


def test_eta_map_scene_view_reads_frames_lazily(eta_map_view, tmp_path, monkeypatch):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-lazy"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(5):
            store.write_frame("default", i, np.ones((6, 6)) * i, {"status": "ok"})

    seen = []
    original = HDF5ResultStore.read_frame

    def wrapped(self, batch, frame_id):
        seen.append(frame_id)
        return original(self, batch, frame_id)

    monkeypatch.setattr(HDF5ResultStore, "read_frame", wrapped)
    spec = SceneSpec(
        id="s-lazy",
        name="lazy",
        type=SceneType.ETA_MAP,
        frame_indices=[0, 1, 2, 3, 4],
        run_id="run-lazy",
    )

    eta_map_view.load(spec, tmp_path)

    _wait_for(lambda: seen == [0])
    assert seen == [0]
    eta_map_view._show_frame(3)
    _wait_for(lambda: 3 in eta_map_view._eta_cache)
    assert seen == [0, 3]
    assert set(eta_map_view._eta_cache.keys()) == {0, 3}


def test_eta_map_scene_view_reads_uncached_frame_off_gui_thread(
    eta_map_view,
    tmp_path,
    monkeypatch,
):
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-async"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(2):
            store.write_frame("default", i, np.ones((6, 6)) * i, {"status": "ok"})

    spec = SceneSpec(
        id="s-async",
        name="async",
        type=SceneType.ETA_MAP,
        frame_indices=[0, 1],
        run_id="run-async",
    )
    eta_map_view.load(spec, tmp_path)
    _wait_for(lambda: 0 in eta_map_view._eta_cache)

    original = HDF5ResultStore.read_frame

    def slow_read(self, batch, frame_id):
        time.sleep(0.25)
        return original(self, batch, frame_id)

    monkeypatch.setattr(HDF5ResultStore, "read_frame", slow_read)

    t0 = time.perf_counter()
    eta_map_view._slider.setValue(1)
    eta_map_view._show_frame(1)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1
    _wait_for(lambda: eta_map_view._eta_map._im is not None)
    rendered = eta_map_view._eta_map._im.get_array()
    np.testing.assert_allclose(np.asarray(rendered), 1.0)


def test_eta_map_scene_view_coalesces_rapid_uncached_frame_requests(
    eta_map_view,
    tmp_path,
    monkeypatch,
):
    from openfcd.io.scene import SceneSpec, SceneType

    class _RunningWorker:
        def isRunning(self):
            return True

    started: list[tuple[int, int, int, int]] = []

    def record_start(generation, request_id, slider_idx, frame_idx):
        started.append((generation, request_id, slider_idx, frame_idx))
        eta_map_view._worker = _RunningWorker()

    monkeypatch.setattr(eta_map_view, "_start_eta_worker", record_start)

    eta_map_view._generation += 1
    eta_map_view._spec = SceneSpec(
        id="coalesce",
        name="coalesce",
        type=SceneType.ETA_MAP,
        frame_indices=[0, 1, 2, 3],
        run_id="run-coalesce",
    )
    eta_map_view._project_path = tmp_path
    eta_map_view._run_id = "run-coalesce"
    eta_map_view._available_frames = {0, 1, 2, 3}
    eta_map_view._eta_cache.clear()
    eta_map_view._queued_eta_request = None
    eta_map_view._request_id = 0
    eta_map_view._worker = _RunningWorker()
    eta_map_view._loading_frame_idx = 0

    try:
        eta_map_view._request_eta_frame(1, 1)
        eta_map_view._request_eta_frame(2, 2)
        eta_map_view._request_eta_frame(3, 3)

        assert started == []
        assert eta_map_view._queued_eta_request == (eta_map_view._generation, 3, 3, 3)
        assert eta_map_view._loading_frame_idx == 3

        eta_map_view._worker = None
        eta_map_view._start_queued_eta_request()

        assert started == [(eta_map_view._generation, 3, 3, 3)]
        assert eta_map_view._queued_eta_request is None
    finally:
        eta_map_view._worker = None
        eta_map_view._queued_eta_request = None
        eta_map_view._loading_frame_idx = None


def test_scene_container_routes_eta_map(scene_container, tmp_path):
    from openfcd.io.scene import SceneSpec, SceneType

    assert scene_container._eta_map_view is None
    spec = SceneSpec(id="x", name="η", type=SceneType.ETA_MAP, frame_indices=[0])
    scene_container.show_scene(spec, tmp_path)
    assert scene_container._eta_map_view is not None
    assert scene_container._stack.currentWidget() is scene_container._eta_map_view


def test_eta_map_empty_clears_previous_image(qapp):
    from openfcd.gui.scenes.eta_map import EtaMap

    w = EtaMap()
    w.set_data(np.ones((4, 4)))
    assert w._im is not None
    w.set_data(np.array([]))
    assert w._im is None
    w.close()


def test_eta_map_reuses_matplotlib_artists_for_same_layout(qapp):
    from openfcd.gui.scenes.eta_map import EtaMap

    w = EtaMap()
    w.set_data(np.ones((4, 4)), colorbar="right")
    first_ax = w._ax
    first_im = w._im
    first_cb = w._cb

    w.set_data(np.ones((4, 4)) * 2.0, colorbar="right")

    assert w._ax is first_ax
    assert w._im is first_im
    assert w._cb is first_cb
    np.testing.assert_allclose(np.asarray(w._im.get_array()), 2.0)
    w.close()


def test_eta_map_rebuilds_artists_when_layout_changes(qapp):
    from openfcd.gui.scenes.eta_map import EtaMap

    w = EtaMap()
    w.set_data(np.ones((4, 4)), colorbar="right")
    first_ax = w._ax
    first_im = w._im

    w.set_data(np.ones((4, 4)), colorbar="bottom")

    assert w._ax is not first_ax
    assert w._im is not first_im
    assert w._cb is not None
    w.close()
