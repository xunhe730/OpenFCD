"""Annotation drawing, image loading and η colors of the preview widget."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsLineItem, QGraphicsTextItem

from openfcd.gui.widgets.preview_widget import PreviewWidget


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def preview(qapp, tmp_path):
    path = tmp_path / "frame.png"
    image = QImage(80, 60, QImage.Format.Format_RGB32)
    image.fill(QColor("gray"))
    assert image.save(str(path))
    widget = PreviewWidget()
    widget.set_image(path)
    yield widget
    widget.close()


def _lines(widget) -> list:
    return [item for item in widget._view._scene.items() if isinstance(item, QGraphicsLineItem)]


def _draw(widget, points) -> None:
    """Move to and click each point as the mouse handlers do."""
    view = widget._view
    for x, y in points:
        pos = QPointF(x, y)
        view._update_crosshair(pos)
        if view._click_points:
            view._update_preview_line(pos)
        view._place_point(pos)


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate() and time.perf_counter() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert predicate()


@pytest.mark.parametrize(
    ("start", "points", "signal"),
    [
        ("start_roi_mode", [(5, 5), (40, 30)], "roi_completed"),
        ("start_mask_mode", [(5, 5), (40, 5), (40, 30), (5, 30)], "mask_completed"),
    ],
)
def test_no_lines_remain_after_drawing_a_region(preview, start, points, signal) -> None:
    completed = []
    getattr(preview, signal).connect(lambda *args: completed.append(args))
    getattr(preview, start)()
    _draw(preview, points)

    assert len(completed) == 1
    assert _lines(preview) == []


def test_no_lines_remain_after_drawing_an_edge(preview) -> None:
    preview.start_edge_mode()
    _draw(preview, [(5, 5), (40, 5), (40, 30)])
    QTest.keyClick(preview._view, Qt.Key.Key_Return)

    assert preview._view._mask_poly is not None
    assert _lines(preview) == []


def test_no_lines_remain_after_cancelling(preview) -> None:
    preview.start_mask_mode()
    _draw(preview, [(5, 5), (40, 5)])
    preview.cancel_annotation()

    assert _lines(preview) == []


def test_undoing_the_only_point_removes_the_cursor_line(preview) -> None:
    preview.start_roi_mode()
    _draw(preview, [(5, 5)])
    preview._view._update_preview_line(QPointF(20, 20))
    preview._view._undo_last_point()

    assert set(_lines(preview)) == {preview._view._crosshair_h, preview._view._crosshair_v}


def test_unreadable_image_is_reported(preview, tmp_path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    preview.set_image_async(path)

    def shown_text() -> list[str]:
        items = preview._view._scene.items()
        return [item.toPlainText() for item in items if isinstance(item, QGraphicsTextItem)]

    _wait_for(lambda: shown_text() != ["Loading image…"])
    assert shown_text() == ["Could not read image broken.png"]


def test_overlay_limits_are_symmetric_like_the_eta_map(preview) -> None:
    eta = np.linspace(-0.2, 1.0, 60 * 80).reshape(60, 80)
    limits = []
    preview._view.eta_overlay_rendered.connect(
        lambda vmin, vmax, _cmap: limits.append((vmin, vmax))
    )
    preview.show_eta_overlay(eta)
    _wait_for(lambda: bool(limits))

    expected = np.percentile(np.abs(eta), 98)
    assert limits == [pytest.approx((-expected, expected))]


def test_colorbar_follows_its_setting(preview) -> None:
    preview.show_eta_overlay(np.linspace(-1.0, 1.0, 60 * 80).reshape(60, 80))
    _wait_for(lambda: preview._eta_state is not None)
    assert preview._colorbar_label.isHidden()

    preview.set_colorbar(True)
    assert not preview._colorbar_label.isHidden()
    assert not preview._colorbar_label.pixmap().isNull()

    preview.set_colorbar(False)
    assert preview._colorbar_label.isHidden()
