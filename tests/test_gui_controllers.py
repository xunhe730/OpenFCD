"""Unit tests for the GUI workers and controllers.

Mostly importability and public-surface checks; behavior is also covered by
test_single_frame.py, test_integration.py and others.
"""

from __future__ import annotations


def test_single_frame_worker_import() -> None:
    """``SingleFrameWorker`` is importable from its module."""
    from PyQt6.QtCore import QThread

    from openfcd.gui.workers.single_frame_worker import SingleFrameWorker

    assert issubclass(SingleFrameWorker, QThread)
    # Public signals declared on the class
    for sig in ("frame_done", "frame_failed", "frame_progress", "reference_resolved"):
        assert hasattr(SingleFrameWorker, sig), f"missing signal: {sig}"


def test_single_frame_worker_backcompat_alias() -> None:
    """The ``_SingleFrameWorker`` alias resolves to ``SingleFrameWorker``."""
    from openfcd.gui.mainwindow import _SingleFrameWorker
    from openfcd.gui.workers.single_frame_worker import SingleFrameWorker

    assert _SingleFrameWorker is SingleFrameWorker


def test_single_frame_runner_idle_state() -> None:
    """``SingleFrameRunner`` starts idle and exposes the forwarded signals."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    _qapp = QApplication.instance() or QApplication([])

    from openfcd.gui.controllers.single_frame_runner import SingleFrameRunner

    runner = SingleFrameRunner()
    assert runner.is_running is False
    runner.cancel()  # no-op when idle, must not raise
    for sig in (
        "frame_done",
        "frame_failed",
        "frame_progress",
        "reference_resolved",
        "worker_finished",
    ):
        assert hasattr(SingleFrameRunner, sig), f"missing signal: {sig}"


def test_run_result_loader_missing_path_returns_none(tmp_path) -> None:
    """The loader returns ``None`` when results.h5 is absent."""
    from openfcd.gui.controllers.run_result_loader import RunResultLoader

    loader = RunResultLoader()
    # No run dir exists yet → load returns None, missing_counts returns {}.
    assert loader.load(tmp_path, "nonexistent-run", []) is None
    assert loader.compute_missing_counts(tmp_path, "nonexistent-run", []) == {}


def test_run_result_bundle_is_frozen_dataclass() -> None:
    """``RunResultBundle`` is immutable (frozen)."""
    import pytest as _pt

    from openfcd.gui.controllers.run_result_loader import RunResultBundle

    bundle = RunResultBundle(run_id="r1")
    assert bundle.eta_frames is None
    assert bundle.eta_mean is None
    assert bundle.frame_index_to_eta == {}
    with _pt.raises(Exception):
        bundle.run_id = "r2"  # frozen dataclass — write should fail


def test_run_result_loader_skips_large_per_frame_restore(monkeypatch, tmp_path) -> None:
    """Opening a large run should not materialise per-frame eta arrays."""
    import numpy as np

    from openfcd.gui.controllers import run_result_loader as module
    from openfcd.gui.controllers.run_result_loader import RunResultLoader
    from openfcd.io.result import HDF5ResultStore

    run_dir = tmp_path / "runs" / "run-large"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        for i in range(3):
            store.write_frame(
                "default",
                i,
                np.full((8, 8), float(i)),
                {"status": "ok", "frame_path": f"frame_{i:06d}.png"},
            )
        store.write_batch("default", {"eta_mean": np.ones((8, 8))}, {})

    monkeypatch.setattr(module, "_PER_RUN_GUARD_BYTES", 8 * 8 * 8 * 2)
    frames = [tmp_path / f"frame_{i:06d}.png" for i in range(3)]

    bundle = RunResultLoader().load(tmp_path, "run-large", frames)

    assert bundle is not None
    assert bundle.eta_mean is not None
    assert bundle.eta_frames is None
    assert bundle.frame_index_to_eta == {}


def test_run_result_loader_lists_frame_indices_without_reading_arrays(
    monkeypatch,
    tmp_path,
) -> None:
    import numpy as np

    from openfcd.gui.controllers.run_result_loader import RunResultLoader
    from openfcd.io.result import HDF5ResultStore

    run_dir = tmp_path / "runs" / "run-list"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        store.write_frame("default", 7, np.ones((4, 5)), {"status": "ok"})
        store.write_frame("default", 3, np.ones((4, 5)), {"status": "ok"})

    def fail_read_frame(self, batch, frame_id):
        raise AssertionError("listing result frames must not read frame arrays")

    monkeypatch.setattr(HDF5ResultStore, "read_frame", fail_read_frame)

    assert RunResultLoader().list_frame_indices(tmp_path, "run-list") == [3, 7]


def test_run_result_loader_can_restore_metadata_only(monkeypatch, tmp_path) -> None:
    import numpy as np

    from openfcd.gui.controllers.run_result_loader import RunResultLoader
    from openfcd.io.result import HDF5ResultStore

    run_dir = tmp_path / "runs" / "run-meta"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w") as store:
        store.write_frame("default", 0, np.ones((4, 4)), {"status": "ok"})
        store.write_batch("default", {"eta_mean": np.ones((4, 4))}, {})

    def fail_read_summary(self, batch, kind):
        raise AssertionError("metadata-only restore must not read eta_mean")

    monkeypatch.setattr(HDF5ResultStore, "read_summary", fail_read_summary)

    bundle = RunResultLoader().load(
        tmp_path,
        "run-meta",
        [],
        load_summary=False,
        load_frame_cache=False,
    )

    assert bundle is not None
    assert bundle.eta_mean is None
    assert bundle.eta_frames is None
    assert bundle.frame_index_to_eta == {}


def test_auto_mask_worker_import() -> None:
    from PyQt6.QtCore import QThread

    from openfcd.gui.workers.auto_mask_worker import AutoMaskWorker

    assert issubclass(AutoMaskWorker, QThread)
    for sig in ("auto_mask_done", "auto_mask_failed", "auto_mask_progress"):
        assert hasattr(AutoMaskWorker, sig), f"missing signal: {sig}"


def test_auto_mask_worker_run_passes_cancel_token(monkeypatch, tmp_path) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QCoreApplication

    _qapp = QCoreApplication.instance() or QCoreApplication([])

    from openfcd.gui.workers.auto_mask_worker import AutoMaskWorker

    seen = []

    def _fake_run_auto_mask(project_path, **kwargs):
        seen.append(kwargs)
        progress_cb = kwargs.get("progress_cb")
        if progress_cb is not None:
            progress_cb(42, "fake progress")
        return {
            "project": str(project_path),
            "backend": kwargs.get("backend"),
            "frames_total": 1,
            "frames_written": 1,
            "needs_review_count": 0,
            "report": str(tmp_path / "report.json"),
        }

    monkeypatch.setattr("openfcd.pipeline.auto_mask_pipeline.run_auto_mask", _fake_run_auto_mask)
    worker = AutoMaskWorker(tmp_path / "project.ofcd", backend="fake", fit_mode="box")
    done = []
    progress = []
    errors = []
    worker.auto_mask_done.connect(done.append)
    worker.auto_mask_progress.connect(lambda pct, label: progress.append((pct, label)))
    worker.auto_mask_failed.connect(errors.append)

    worker.run()

    assert seen and seen[0].get("cancel") is not None
    assert seen[0]["fit_mode"] == "box"
    assert done and done[0]["frames_written"] == 1
    assert progress == [(42, "fake progress")]
    assert errors == []


def test_scene_coordinator_async_display_reuses_canonical_mask_resolver() -> None:
    """Async image completion must not redraw the compatibility polygon."""
    from types import SimpleNamespace

    from PyQt6.QtCore import QObject

    from openfcd.gui.controllers.scene_coordinator import SceneCoordinator

    class _Spin:
        def blockSignals(self, _blocked):
            return None

        def setValue(self, _value):
            return None

    class _Panel:
        def __init__(self):
            self._dilate_spin = _Spin()

        def set_reference_preview(self, _enabled):
            return None

        def set_frame_info(self, *_args):
            return None

        def set_roi(self, *_args):
            return None

        def set_mask_status(self, _status):
            raise AssertionError("canonical resolver owns Auto Mask status")

        def set_dilate_effective_px(self, _pixels):
            return None

    class _Preview:
        def clear_overlays(self):
            return None

        def show_mask(self, *_args, **_kwargs):
            raise AssertionError("compatibility polygon must not replace raw HDF5 mask")

    parent = QObject()
    refreshed = []
    parent._frames = [SimpleNamespace(name="frame_000001.png")]
    parent._properties = SimpleNamespace(image_properties_panel=_Panel())
    parent._preview = _Preview()
    parent._session = SimpleNamespace(
        has_project=True,
        annotation=SimpleNamespace(
            roi=SimpleNamespace(is_empty=True),
            dilate_cells=3.0,
            cell_mm=1.0,
            frame_polygons={
                "frame_000001.png": [SimpleNamespace(vertices=[(1, 1), (2, 1), (2, 2), (1, 2)])]
            },
        ),
    )
    parent._refresh_current_annotation_overlay = lambda: refreshed.append(True)

    SceneCoordinator(parent)._apply_image_frame_state(0, (640, 480))

    assert refreshed == [True]


def test_image_properties_panel_exposes_auto_mask_status() -> None:
    from openfcd.gui.panels.properties.image import ImagePropertiesPanel

    assert hasattr(ImagePropertiesPanel, "set_auto_mask_status")


def test_image_properties_panel_exposes_body_mask_modes(qapp) -> None:
    from openfcd.gui.panels.properties.image import ImagePropertiesPanel

    panel = ImagePropertiesPanel()

    assert hasattr(panel, "trace_body_edge_clicked")
    assert hasattr(panel, "cancel_drawing_clicked")
    assert panel.auto_mask_annotation_mode() == "box"
    panel._btn_prompt_edge.click()
    assert panel.auto_mask_annotation_mode() == "edge"
    panel._btn_prompt_box.click()
    assert panel.auto_mask_annotation_mode() == "box"


def test_preview_widget_edge_mode_emits_multi_point_polygon(qapp) -> None:
    from PyQt6.QtCore import QPointF

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    widget = PreviewWidget()
    emitted = []
    widget.edge_completed.connect(emitted.append)

    widget.start_edge_mode()
    widget._view._place_point(QPointF(1, 1))
    widget._view._place_point(QPointF(5, 1))
    widget._view._place_point(QPointF(5, 5))
    widget._view._place_point(QPointF(1, 5))
    widget._view._complete_edge_if_ready()

    assert emitted == [[[1, 1], [1, 5], [5, 5], [5, 1]]]


def test_preview_four_point_box_finishes_on_fourth_click(qapp) -> None:
    from PyQt6.QtCore import QPointF

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    widget = PreviewWidget()
    emitted = []
    widget.mask_completed.connect(lambda vertices, forward: emitted.append((vertices, forward)))

    widget.start_mask_mode()
    widget._view._place_point(QPointF(1, 1))
    widget._view._place_point(QPointF(5, 1))
    widget._view._place_point(QPointF(5, 5))
    assert emitted == []
    widget._view._place_point(QPointF(1, 5))

    assert emitted[0][0] == [[1, 1], [1, 5], [5, 5], [5, 1]]
    assert widget._view._mask_poly is not None


def test_auto_mask_overlay_prefers_manual_then_candidate_then_active() -> None:
    from openfcd.gui.mainwindow import _select_auto_mask_overlay_run

    active = {"run_id": "accepted-old"}
    candidate = {
        "candidate_run_id": "candidate-new",
        "anchors": {},
        "frames": {},
    }
    assert _select_auto_mask_overlay_run(candidate, active, "frame.png") == "candidate-new"

    candidate["anchors"] = {"frame.png": {"source": "manual_override", "visibility": "present"}}
    assert _select_auto_mask_overlay_run(candidate, active, "frame.png") is None

    assert _select_auto_mask_overlay_run({}, active, "frame.png") == "accepted-old"


def test_preview_redraw_replaces_all_old_mask_overlays(qapp) -> None:
    import numpy as np

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    widget = PreviewWidget()
    widget.show_binary_mask(np.ones((8, 8), dtype=bool))
    widget.show_mask([[1, 1], [1, 5], [5, 5], [5, 1]])
    assert widget._view._binary_mask_item is None
    assert len(widget._view._handles) == 4

    widget.show_mask([[2, 2], [2, 6], [6, 6], [6, 2]])
    assert len(widget._view._handles) == 4
    assert widget._view._mask_poly is not None

    widget.clear_mask_overlay()
    assert widget._view._mask_poly is None
    assert widget._view._binary_mask_item is None
    assert widget._view._handles == []


def test_binary_mask_preview_accepts_fcd_dilation(qapp) -> None:
    import numpy as np

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    mask = np.zeros((24, 24), dtype=bool)
    mask[10:14, 10:14] = True
    widget = PreviewWidget()

    widget.show_binary_mask(mask, dilate_px=5)

    assert widget._view._binary_mask_item is not None


def test_preview_escape_reports_annotation_cancel(qapp) -> None:
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    widget = PreviewWidget()
    cancelled = []
    widget.annotation_cancelled.connect(lambda: cancelled.append(True))
    widget.start_edge_mode()

    QTest.keyClick(widget._view, Qt.Key.Key_Escape)

    assert cancelled == [True]


def test_preview_widget_caches_loaded_images(qapp, tmp_path) -> None:
    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    path = tmp_path / "frame.png"
    image = QImage(8, 6, QImage.Format.Format_RGB32)
    image.fill(QColor("#336699"))
    assert image.save(str(path))

    widget = PreviewWidget()
    widget.set_image(path)
    widget.set_image(path)

    key = str(path)
    assert widget.current_image_size() == (8, 6)
    assert list(widget._view._image_cache.keys()) == [key]
    widget.prefetch_images([path])
    assert key not in widget._view._prefetch_inflight


def test_preview_widget_async_image_load_avoids_sync_reader(qapp, tmp_path, monkeypatch) -> None:
    import time

    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    path = tmp_path / "frame.png"
    image = QImage(8, 6, QImage.Format.Format_RGB32)
    image.fill(QColor("#336699"))
    assert image.save(str(path))

    widget = PreviewWidget()

    def fail_sync_reader(_path):
        raise AssertionError("set_image_async must not decode cache misses synchronously")

    monkeypatch.setattr(widget._view, "_read_image", fail_sync_reader)
    emitted = []
    widget.image_displayed.connect(lambda key, w, h: emitted.append((key, w, h)))

    loaded_now = widget.set_image_async(path)

    assert loaded_now is False
    assert widget.current_image_size() is None

    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline and not emitted:
        qapp.processEvents()
        time.sleep(0.01)

    assert emitted == [(str(path), 8, 6)]
    assert widget.current_image_size() == (8, 6)


def test_preview_widget_async_image_load_discards_stale_result(qapp, tmp_path, monkeypatch) -> None:
    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    path1 = tmp_path / "frame1.png"
    path2 = tmp_path / "frame2.png"
    image1 = QImage(8, 6, QImage.Format.Format_RGB32)
    image1.fill(QColor("#336699"))
    image2 = QImage(11, 7, QImage.Format.Format_RGB32)
    image2.fill(QColor("#663399"))
    assert image1.save(str(path1))
    assert image2.save(str(path2))

    class _NoopPool:
        def start(self, _task):
            pass

    widget = PreviewWidget()
    widget._view._prefetch_pool = _NoopPool()
    emitted = []
    widget.image_displayed.connect(lambda key, w, h: emitted.append((key, w, h)))

    assert widget.set_image_async(path1) is False
    assert widget.set_image_async(path2) is False

    widget._view._on_prefetched_image(str(path1), image1)
    assert emitted == []
    assert widget.current_image_size() is None

    widget._view._on_prefetched_image(str(path2), image2)
    assert emitted == [(str(path2), 11, 7)]
    assert widget.current_image_size() == (11, 7)


def test_preview_widget_async_image_load_coalesces_rapid_requests(qapp, tmp_path) -> None:
    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets.preview_widget import PreviewWidget

    paths = [tmp_path / f"frame{i}.png" for i in range(3)]
    images = []
    for index, path in enumerate(paths):
        image = QImage(8 + index, 6 + index, QImage.Format.Format_RGB32)
        image.fill(QColor("#336699"))
        assert image.save(str(path))
        images.append(image)

    class _NoopPool:
        def __init__(self) -> None:
            self.tasks = []

        def start(self, task) -> None:
            self.tasks.append(task)

    widget = PreviewWidget()
    pool = _NoopPool()
    widget._view._prefetch_pool = pool
    emitted = []
    widget.image_displayed.connect(lambda key, w, h: emitted.append((key, w, h)))

    assert widget.set_image_async(paths[0]) is False
    assert widget.set_image_async(paths[1]) is False
    assert widget.set_image_async(paths[2]) is False

    assert len(pool.tasks) == 1
    assert widget._view._display_load_key == str(paths[0])
    assert widget._view._pending_display_key == str(paths[2])

    widget._view._on_prefetched_image(str(paths[0]), images[0])
    assert emitted == []
    assert widget.current_image_size() is None
    assert len(pool.tasks) == 2
    assert widget._view._display_load_key == str(paths[2])

    widget._view._on_prefetched_image(str(paths[2]), images[2])
    assert emitted == [(str(paths[2]), 10, 8)]
    assert widget.current_image_size() == (10, 8)


def test_preview_widget_prefetch_has_small_inflight_budget(qapp, tmp_path) -> None:
    from openfcd.gui.widgets.preview_widget import PreviewWidget

    paths = [tmp_path / f"frame{i}.png" for i in range(4)]
    for path in paths:
        path.touch()

    class _NoopPool:
        def __init__(self) -> None:
            self.tasks = []

        def start(self, task) -> None:
            self.tasks.append(task)

    widget = PreviewWidget()
    pool = _NoopPool()
    widget._view._prefetch_pool = pool

    widget.prefetch_images(paths)

    assert len(pool.tasks) == 2
    assert widget._view._prefetch_inflight_count() == 2
    assert widget._view._prefetch_inflight == {str(paths[0]), str(paths[1])}


def test_slider_frame_change_uses_async_preview_for_cache_miss() -> None:
    from pathlib import Path

    from openfcd.gui.mainwindow import MainWindow

    class _Preview:
        def __init__(self) -> None:
            self.async_calls = []

        def set_image(self, _path) -> None:
            raise AssertionError("Slider navigation must not decode images synchronously")

        def set_image_async(self, path) -> bool:
            self.async_calls.append(path)
            return False

    window = MainWindow.__new__(MainWindow)
    window._frames = [Path("frame0.png"), Path("frame1.png")]
    window._current_frame_idx = 0
    window._selected_reference_path = Path("ref.png")
    window._preview = _Preview()
    refreshed = []
    reapplied = []
    window._refresh_current_annotation_overlay = lambda: refreshed.append(True)
    window._reapply_run_eta = lambda: reapplied.append(True)

    MainWindow._on_slider_frame_changed(window, 1)

    assert window._current_frame_idx == 1
    assert window._selected_reference_path is None
    assert window._preview.async_calls == [Path("frame1.png")]
    assert refreshed == []
    assert reapplied == []


def test_slider_frame_change_reapplies_overlay_on_async_cache_hit() -> None:
    from pathlib import Path

    from openfcd.gui.mainwindow import MainWindow

    class _Preview:
        def __init__(self) -> None:
            self.async_calls = []

        def set_image(self, _path) -> None:
            raise AssertionError("Slider navigation must use set_image_async")

        def set_image_async(self, path) -> bool:
            self.async_calls.append(path)
            return True

    window = MainWindow.__new__(MainWindow)
    window._frames = [Path("frame0.png"), Path("frame1.png")]
    window._current_frame_idx = 0
    window._selected_reference_path = Path("ref.png")
    window._preview = _Preview()
    refreshed = []
    reapplied = []
    window._refresh_current_annotation_overlay = lambda: refreshed.append(True)
    window._reapply_run_eta = lambda: reapplied.append(True)

    MainWindow._on_slider_frame_changed(window, 1)

    assert window._preview.async_calls == [Path("frame1.png")]
    assert refreshed == [True]
    assert reapplied == [True]


def test_preview_eta_overlay_colormap_runs_off_gui_thread(qapp, tmp_path, monkeypatch) -> None:
    import time

    import numpy as np
    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets import preview_widget as module
    from openfcd.gui.widgets.preview_widget import PreviewWidget

    path = tmp_path / "frame.png"
    image = QImage(32, 24, QImage.Format.Format_RGB32)
    image.fill(QColor("#111111"))
    assert image.save(str(path))

    widget = PreviewWidget()
    widget.set_image(path)

    original_nanpercentile = module.np.nanpercentile

    def slow_nanpercentile(*args, **kwargs):
        time.sleep(0.20)
        return original_nanpercentile(*args, **kwargs)

    monkeypatch.setattr(module.np, "nanpercentile", slow_nanpercentile)

    eta = np.linspace(-1.0, 1.0, 24 * 32, dtype=float).reshape(24, 32)
    t0 = time.perf_counter()
    widget.show_eta_overlay(eta)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.1

    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if widget._view._eta_overlay_item is not None:
            break
        time.sleep(0.01)

    assert widget._view._eta_overlay_item is not None
    assert widget._eta_state is not None


def test_preview_eta_overlay_stale_render_discarded_after_image_change(
    qapp,
    tmp_path,
    monkeypatch,
) -> None:
    import time

    import numpy as np
    from PyQt6.QtGui import QColor, QImage

    from openfcd.gui.widgets import preview_widget as module
    from openfcd.gui.widgets.preview_widget import PreviewWidget

    path1 = tmp_path / "frame1.png"
    path2 = tmp_path / "frame2.png"
    for path, color in ((path1, "#111111"), (path2, "#222222")):
        image = QImage(32, 24, QImage.Format.Format_RGB32)
        image.fill(QColor(color))
        assert image.save(str(path))

    widget = PreviewWidget()
    widget.set_image(path1)

    original_nanpercentile = module.np.nanpercentile

    def slow_nanpercentile(*args, **kwargs):
        time.sleep(0.15)
        return original_nanpercentile(*args, **kwargs)

    monkeypatch.setattr(module.np, "nanpercentile", slow_nanpercentile)

    eta = np.linspace(-1.0, 1.0, 24 * 32, dtype=float).reshape(24, 32)
    widget.show_eta_overlay(eta)
    widget.set_image(path2)

    deadline = time.perf_counter() + 1.0
    while time.perf_counter() < deadline:
        qapp.processEvents()
        time.sleep(0.01)

    assert widget._view._eta_overlay_item is None
    assert widget._eta_state is None
