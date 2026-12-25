import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def rms_view(qapp):
    from openfcd.gui.scenes.rms_scene import RmsSceneView

    w = RmsSceneView()
    yield w
    # Wait for any background worker to finish before closing
    if w._worker is not None:
        w._worker.quit()
        w._worker.wait(3000)
    w.close()


def test_rms_scene_view_loads_without_h5(rms_view, tmp_path):
    from openfcd.io.scene import SceneSpec, SceneType

    spec = SceneSpec(id="r1", name="wake RMS", type=SceneType.RMS, frame_indices=[0, 1, 2])
    rms_view.load(spec, tmp_path)
    # Worker will emit result_ready(None) since no h5 exists; wait for it
    if rms_view._worker is not None:
        rms_view._worker.wait(3000)
    assert "wake RMS" in rms_view._title.text()


def test_rms_worker_computes_correctly(tmp_path):
    from openfcd.gui.scenes.rms_scene import _RmsWorker
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    # Write 3 frames of constant value 2.0
    run_dir = tmp_path / "runs" / "run-rms"
    run_dir.mkdir(parents=True)
    store = HDF5ResultStore.open(run_dir / "results.h5", "w")
    for i in range(3):
        store.write_frame("default", i, np.full((8, 8), 2.0), {"status": "ok"})
    store.close()

    spec = SceneSpec(
        id="r2",
        name="t",
        type=SceneType.RMS,
        frame_indices=[0, 1, 2],
        run_id="run-rms",
    )
    received = []
    worker = _RmsWorker(run_dir / "results.h5", spec.frame_indices)
    worker.result_ready.connect(received.append)
    worker.run()  # direct call for testing
    assert len(received) == 1
    rms = received[0]
    assert rms is not None
    np.testing.assert_allclose(rms, 2.0, atol=1e-10)


def test_rms_worker_uses_summary_for_full_batch(monkeypatch, tmp_path):
    from openfcd.gui.scenes.rms_scene import _RmsWorker
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-rms-summary"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(3):
            store.write_frame("default", i, np.full((4, 4), i + 1.0), {"status": "ok"})
        store.write_batch("default", {"eta_rms": np.full((4, 4), 7.0)}, {})

    def fail_read_frame(self, batch, frame_id):
        raise AssertionError("full-batch RMS scene should use eta_rms summary")

    monkeypatch.setattr(HDF5ResultStore, "read_frame", fail_read_frame)

    spec = SceneSpec(
        id="r-summary",
        name="summary",
        type=SceneType.RMS,
        frame_indices=[0, 1, 2],
        run_id="run-rms-summary",
    )
    received = []
    worker = _RmsWorker(run_dir / "results.h5", spec.frame_indices)
    worker.result_ready.connect(received.append)
    worker.run()

    assert len(received) == 1
    np.testing.assert_allclose(received[0], 7.0)


def test_rms_worker_partial_scene_falls_back_to_streaming(monkeypatch, tmp_path):
    from openfcd.gui.scenes.rms_scene import _RmsWorker
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-rms-partial"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(3):
            store.write_frame("default", i, np.full((4, 4), i + 1.0), {"status": "ok"})
        store.write_batch("default", {"eta_rms": np.full((4, 4), 99.0)}, {})

    seen = []
    original = HDF5ResultStore.read_frame

    def wrapped(self, batch, frame_id):
        seen.append(frame_id)
        return original(self, batch, frame_id)

    monkeypatch.setattr(HDF5ResultStore, "read_frame", wrapped)

    spec = SceneSpec(
        id="r-partial",
        name="partial",
        type=SceneType.RMS,
        frame_indices=[1, 2],
        run_id="run-rms-partial",
    )
    received = []
    worker = _RmsWorker(run_dir / "results.h5", spec.frame_indices)
    worker.result_ready.connect(received.append)
    worker.run()

    assert seen == [1, 2]
    np.testing.assert_allclose(received[0], np.sqrt((2.0**2 + 3.0**2) / 2.0))


def test_rms_nan_frames_handled(tmp_path):
    from openfcd.gui.scenes.rms_scene import _RmsWorker
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import SceneSpec, SceneType

    run_dir = tmp_path / "runs" / "run-nan"
    run_dir.mkdir(parents=True)
    store = HDF5ResultStore.open(run_dir / "results.h5", "w")
    arr = np.ones((4, 4))
    arr[0, 0] = np.nan
    store.write_frame("default", 0, arr, {"status": "ok"})
    store.close()

    spec = SceneSpec(
        id="r3",
        name="t",
        type=SceneType.RMS,
        frame_indices=[0],
        run_id="run-nan",
    )
    received = []
    worker = _RmsWorker(run_dir / "results.h5", spec.frame_indices)
    worker.result_ready.connect(received.append)
    worker.run()
    rms = received[0]
    assert rms is not None
    assert np.isnan(rms[0, 0])
    np.testing.assert_allclose(rms[1:, 1:], 1.0, atol=1e-10)


def test_rms_replaced_worker_does_not_update_current_scene(rms_view):
    rms_view._generation = 2
    rms_view._cached_rms = None
    stale = np.ones((3, 3))
    current = np.ones((3, 3)) * 2
    rms_view._on_result(1, stale)
    assert rms_view._cached_rms is None
    rms_view._on_result(2, current)
    np.testing.assert_allclose(rms_view._cached_rms, current)


def test_rms_scene_colorbar_label(qapp):
    from openfcd.gui.scenes.rms_scene import RmsSceneView

    view = RmsSceneView()
    view._show_rms(np.ones((4, 4)))

    assert view._eta_map._cb is not None
    assert view._eta_map._cb.ax.yaxis.label.get_text() == "η RMS [mm]"
    view.close()


def _write_constant_run(project, run_id: str, values: list[float]) -> None:
    from openfcd.io.result import HDF5ResultStore

    run_dir = project / "runs" / run_id
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for idx, value in enumerate(values):
            store.write_frame("default", idx, np.full((4, 4), value), {"status": "ok"})


def _wait_for_rms(view) -> None:
    import time

    deadline = time.perf_counter() + 5.0
    while view._cached_rms is None and time.perf_counter() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert view._cached_rms is not None


def test_rms_scale_starts_at_zero_and_follows_settings(qapp):
    from openfcd.gui.scenes.rms_scene import RmsSceneView

    view = RmsSceneView()
    view._show_rms(np.linspace(0.5, 2.0, 16).reshape(4, 4))
    vmin, vmax = view._eta_map._im.get_clim()
    assert vmin == 0.0
    assert 1.9 < vmax <= 2.0

    view._cached_rms = np.ones((4, 4))
    view.apply_viz({"vmin": "0.2", "vmax": 5, "colorbar": "none", "title": "Wake"})
    assert view._eta_map._im.get_clim() == (0.2, 5.0)
    assert view._eta_map._cb is None
    assert view._title.text() == "Wake"
    view.close()


def test_rms_is_recomputed_when_frames_or_run_change(qapp, tmp_path):
    from openfcd.gui.scenes.rms_scene import RmsSceneView
    from openfcd.io.scene import SceneSpec, SceneType

    _write_constant_run(tmp_path, "run-a", [1.0, 3.0])
    _write_constant_run(tmp_path, "run-b", [7.0, 7.0])
    view = RmsSceneView()
    for run_id, frames, expected in (("run-a", [0], 1.0), ("run-a", [1], 3.0), ("run-b", [1], 7.0)):
        view.load(
            SceneSpec(id="same", name="s", type=SceneType.RMS, frame_indices=frames, run_id=run_id),
            tmp_path,
        )
        _wait_for_rms(view)
        np.testing.assert_allclose(view._cached_rms, expected)
    view.close()


def test_rms_worker_reports_an_unreadable_frame(monkeypatch, tmp_path):
    from openfcd.gui.scenes.rms_scene import _RmsWorker
    from openfcd.io.result import HDF5ResultStore

    _write_constant_run(tmp_path, "run-a", [1.0, 3.0])

    def fail(self, batch, frame_id):
        raise OSError("damaged chunk")

    monkeypatch.setattr(HDF5ResultStore, "read_frame", fail)
    results, failures = [], []
    worker = _RmsWorker(tmp_path / "runs" / "run-a" / "results.h5", [0])
    worker.result_ready.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()

    assert results == []
    assert failures == ["damaged chunk"]
