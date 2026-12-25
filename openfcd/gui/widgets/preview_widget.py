"""Image preview with crosshair, frame slider, η overlay and annotation.

Annotation modes:
  - ROI: two opposite corners give a rectangle.
  - MASK: four clicks, front-left, front-right, back-right, back-left, give a
    polygon and its forward direction.
  - EDGE: three or more points give a polygon tracing the body edge.

Annotation coordinates are (row, col) image pixels.
"""

from __future__ import annotations

import io
import math
from collections import OrderedDict
from enum import Enum, auto
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QObject, QPointF, QRectF, QRunnable, Qt, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from openfcd.core.eta_view import compute_eta_color_range
from openfcd.gui import tokens


class AnnotationMode(Enum):
    NONE = auto()
    ROI = auto()  # two-click rectangle
    MASK = auto()  # four-click clockwise polygon
    EDGE = auto()  # multi-point edge polygon


class _ImagePrefetchSignals(QObject):
    loaded = pyqtSignal(str, object)  # path, QImage


class _EtaOverlaySignals(QObject):
    # request id, RGBA uint8 array or None, vmin, vmax, colormap name
    rendered = pyqtSignal(int, object, float, float, str)


class _ImagePrefetchTask(QRunnable):
    def __init__(self, path: str, signals: _ImagePrefetchSignals) -> None:
        super().__init__()
        self._path = path
        self._signals = signals

    def run(self) -> None:
        self._signals.loaded.emit(self._path, QImage(self._path))


class _EtaOverlayRenderTask(QRunnable):
    """Map η to RGBA in a pool thread, with the automatic limits of the η map scenes.

    With overlap on, valid pixels are translucent and the rest transparent.
    Otherwise the result is opaque and invalid pixels take the background colour.
    """

    def __init__(
        self,
        request_id: int,
        eta: np.ndarray,
        *,
        cmap_name: str,
        opacity: float,
        overlap_on: bool,
        background_hex: str,
        signals: _EtaOverlaySignals,
    ) -> None:
        super().__init__()
        self._request_id = request_id
        self._eta = np.asarray(eta, dtype=np.float64)
        self._cmap_name = cmap_name
        self._opacity = float(opacity)
        self._overlap_on = bool(overlap_on)
        self._background_hex = background_hex
        self._signals = signals

    def run(self) -> None:
        try:
            from matplotlib import colormaps

            arr = self._eta
            valid = np.isfinite(arr)
            if not valid.any():
                self._signals.rendered.emit(self._request_id, None, 0.0, 0.0, self._cmap_name)
                return

            vmin, vmax = compute_eta_color_range(arr, None, cmap=self._cmap_name)
            norm = np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
            rgba = colormaps[self._cmap_name](norm)

            if self._overlap_on:
                rgba[..., 3] = np.where(valid, self._opacity, 0.0)
            else:
                h = self._background_hex.lstrip("#")
                r, g, b = (
                    int(h[0:2], 16) / 255.0,
                    int(h[2:4], 16) / 255.0,
                    int(h[4:6], 16) / 255.0,
                )
                rgba[..., 3] = 1.0
                rgba[~valid, :3] = [r, g, b]

            rgba_u8 = np.ascontiguousarray(np.round(rgba * 255).astype(np.uint8))
            self._signals.rendered.emit(self._request_id, rgba_u8, vmin, vmax, self._cmap_name)
        except Exception:
            self._signals.rendered.emit(self._request_id, None, 0.0, 0.0, self._cmap_name)


class _Handle(QGraphicsEllipseItem):
    """Vertex marker dot."""

    def __init__(self, x: float, y: float, idx: int, color: str = "#FFD700"):
        r = 5.0
        super().__init__(-r, -r, 2 * r, 2 * r)
        self.setPos(x, y)
        self.idx = idx
        self.setBrush(QBrush(QColor(color)))
        self.setZValue(20)
        pen = QPen(QColor(color), 1)
        pen.setCosmetic(True)
        self.setPen(pen)


class _ImageView(QGraphicsView):
    """Zoomable, pannable image viewer with annotation and overlays."""

    _IMAGE_CACHE_LIMIT = 8
    _PREFETCH_INFLIGHT_LIMIT = 2

    pixel_hovered = pyqtSignal(int, int, int)
    # row0, col0, height, width
    roi_completed = pyqtSignal(int, int, int, int)
    # four [row, col] vertices, unit forward direction [dy, dx]
    mask_completed = pyqtSignal(list, list)
    # three or more [row, col] vertices
    edge_completed = pyqtSignal(list)
    annotation_cancelled = pyqtSignal()
    # zero-based point index, row, col
    point_placed = pyqtSignal(int, int, int)
    # vmin, vmax, colormap name
    eta_overlay_rendered = pyqtSignal(float, float, str)
    image_displayed = pyqtSignal(str, int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._qimage: QImage | None = None
        self._zoom_factor = 1.0
        self._panning = False
        self._pan_start = QPointF()
        self._eta_overlay_item: QGraphicsPixmapItem | None = None
        self._image_cache: OrderedDict[str, QImage] = OrderedDict()
        self._prefetch_inflight: set[str] = set()
        self._pending_display_key: str | None = None
        self._display_load_key: str | None = None
        self._prefetch_signals = _ImagePrefetchSignals(self)
        self._prefetch_signals.loaded.connect(self._on_prefetched_image)
        self._eta_render_request_id = 0
        self._eta_render_signals = _EtaOverlaySignals(self)
        self._eta_render_signals.rendered.connect(self._on_eta_overlay_rendered)
        self._prefetch_pool = QThreadPool.globalInstance()

        # Crosshair
        self.crosshair_enabled = False
        self._crosshair_h = None
        self._crosshair_v = None
        self._ch_pen = QPen(QColor("#FFD700"))
        self._ch_pen.setWidth(1)
        self._ch_pen.setStyle(Qt.PenStyle.DashLine)
        self._ch_pen.setCosmetic(True)

        # Annotation state
        self._mode = AnnotationMode.NONE
        self._click_points: list[QPointF] = []  # scene coords
        self._handles: list[_Handle] = []
        self._preview_lines: list[QGraphicsLineItem] = []
        self._cursor_line: QGraphicsLineItem | None = None
        self._roi_rect: QGraphicsRectItem | None = None
        self._roi_mask_item: QGraphicsPathItem | None = None
        self._mask_poly: QGraphicsPolygonItem | None = None
        self._mask_dilate_item: QGraphicsPathItem | None = None
        self._binary_mask_item: QGraphicsPixmapItem | None = None

        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self.setStyleSheet(f"QGraphicsView {{ background: {tokens.BG_PRIMARY}; border: none; }}")

    # Image
    def _reset_item_refs(self) -> None:
        self._eta_render_request_id += 1
        self._pixmap_item = None
        self._eta_overlay_item = None
        self._roi_rect = None
        self._roi_mask_item = None
        self._mask_poly = None
        self._binary_mask_item = None
        self._mask_dilate_item = None
        self._handles.clear()
        self._preview_lines.clear()
        self._crosshair_h = None
        self._crosshair_v = None
        self._cursor_line = None

    def _cache_key(self, path: Path | str) -> str:
        return str(Path(path))

    def _cached_image(self, key: str) -> QImage | None:
        qimg = self._image_cache.pop(key, None)
        if qimg is None:
            return None
        self._image_cache[key] = qimg
        return QImage(qimg)

    def _put_cached_image(self, key: str, qimg: QImage) -> None:
        if qimg.isNull():
            return
        self._image_cache[key] = QImage(qimg)
        self._image_cache.move_to_end(key)
        while len(self._image_cache) > self._IMAGE_CACHE_LIMIT:
            self._image_cache.popitem(last=False)

    def _read_image(self, path: Path | str) -> QImage:
        key = self._cache_key(path)
        cached = self._cached_image(key)
        if cached is not None:
            return cached
        qimg = QImage(key)
        self._put_cached_image(key, qimg)
        return qimg

    def prefetch_images(self, paths: list[Path | str]) -> None:
        for path in paths:
            key = self._cache_key(path)
            if key in self._image_cache or key in self._prefetch_inflight:
                continue
            if self._prefetch_inflight_count() >= self._PREFETCH_INFLIGHT_LIMIT:
                break
            self._prefetch_inflight.add(key)
            self._prefetch_pool.start(_ImagePrefetchTask(key, self._prefetch_signals))

    def _prefetch_inflight_count(self) -> int:
        count = len(self._prefetch_inflight)
        if self._display_load_key in self._prefetch_inflight:
            count -= 1
        return max(0, count)

    def _start_display_load(self, key: str) -> None:
        """Read ``key`` in the background unless a display read is in progress.

        When that read finishes, the latest requested image is loaded, so fast
        scrubbing skips the images in between.
        """
        if self._display_load_key is not None or key in self._prefetch_inflight:
            return
        self._display_load_key = key
        self._prefetch_inflight.add(key)
        self._prefetch_pool.start(_ImagePrefetchTask(key, self._prefetch_signals))

    def _on_prefetched_image(self, key: str, qimg: QImage) -> None:
        self._prefetch_inflight.discard(key)
        was_display_load = key == self._display_load_key
        if was_display_load:
            self._display_load_key = None
        if key == self._pending_display_key:
            self._pending_display_key = None
            if qimg.isNull():
                self._show_text(f"Could not read image {Path(key).name}")
            else:
                self._display_qimage(key, qimg)
            return
        if not was_display_load:
            self._put_cached_image(key, qimg)
        pending = self._pending_display_key
        if pending is not None:
            cached = self._cached_image(pending)
            if cached is not None:
                self._pending_display_key = None
                self._display_qimage(pending, cached)
            else:
                self._start_display_load(pending)

    def current_image_size(self) -> tuple[int, int] | None:
        if self._qimage is None or self._qimage.isNull():
            return None
        return self._qimage.width(), self._qimage.height()

    def _display_qimage(self, key: str, qimg: QImage) -> None:
        if qimg.isNull():
            return
        self._put_cached_image(key, qimg)
        self.set_annotation_mode(AnnotationMode.NONE)
        self._qimage = QImage(qimg)
        pixmap = QPixmap.fromImage(self._qimage)
        self._scene.clear()
        self._reset_item_refs()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.image_displayed.emit(key, self._qimage.width(), self._qimage.height())
        # Defer until the viewport is laid out, then fit.
        QTimer.singleShot(0, self.fit_in_view)

    def set_image(self, path: Path | str) -> None:
        key = self._cache_key(path)
        qimg = self._read_image(path)
        self._pending_display_key = None
        self._display_qimage(key, qimg)

    def _show_text(self, text: str) -> None:
        """Replace the image by a short message."""
        self._scene.clear()
        self._reset_item_refs()
        self._qimage = None
        self._scene.addText(text).setDefaultTextColor(QColor(tokens.TEXT_SECONDARY))

    def set_image_async(self, path: Path | str) -> bool:
        """Display an image without decoding cache misses on the GUI thread.

        Returns True when the image was already cached and displayed
        synchronously; returns False when a background read was scheduled.
        """
        key = self._cache_key(path)
        cached = self._cached_image(key)
        if cached is not None:
            self._pending_display_key = None
            self._display_qimage(key, cached)
            return True

        self.set_annotation_mode(AnnotationMode.NONE)
        self._pending_display_key = key
        self._show_text("Loading image…")
        if key in self._prefetch_inflight:
            return False
        self._start_display_load(key)
        return False

    def fit_in_view(self) -> None:
        """Fit the image to the viewport, keeping its aspect ratio."""
        if self._pixmap_item:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom_factor = 1.0

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._pixmap_item:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    # Annotation mode
    def set_annotation_mode(self, mode: AnnotationMode) -> None:
        self._mode = mode
        self._click_points.clear()
        self._clear_annotation_items()
        if mode != AnnotationMode.NONE:
            self.crosshair_enabled = True
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.crosshair_enabled = False
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _remove_item(self, item: QGraphicsItem | None) -> None:
        """Remove ``item`` from the scene unless it is already gone."""
        try:
            if item is not None and item.scene():
                self._scene.removeItem(item)
        except RuntimeError:  # deleted by QGraphicsScene.clear()
            pass

    def _clear_annotation_items(self) -> None:
        """Remove the vertices, connecting lines, cursor line and crosshair."""
        for item in (*self._handles, *self._preview_lines):
            self._remove_item(item)
        self._handles.clear()
        self._preview_lines.clear()
        self._remove_cursor_line()
        self._remove_crosshair()

    def clear_eta_overlay(self) -> None:
        """Remove the η overlay, keeping the ROI and mask."""
        self._eta_render_request_id += 1
        self._remove_item(self._eta_overlay_item)
        self._eta_overlay_item = None
        if self._pixmap_item:
            self._pixmap_item.setVisible(True)

    def clear_overlays(self) -> None:
        """Remove the η, ROI and mask overlays."""
        self.clear_eta_overlay()
        self._remove_roi()
        self.clear_mask_overlay()

    def _remove_roi(self) -> None:
        self._remove_item(self._roi_rect)
        self._roi_rect = None
        self._remove_item(self._roi_mask_item)
        self._roi_mask_item = None

    def clear_mask_overlay(self) -> None:
        """Remove the polygon, pixel mask, dilation band and vertex handles."""
        self._remove_item(self._mask_poly)
        self._mask_poly = None
        self._remove_item(self._mask_dilate_item)
        self._mask_dilate_item = None
        self._remove_item(self._binary_mask_item)
        self._binary_mask_item = None
        self._clear_annotation_items()

    def show_eta_overlay(
        self,
        eta_mm: np.ndarray,
        *,
        opacity: float = 0.55,
        cmap_name: str = "RdBu_r",
        show_overlap: bool = True,
    ) -> None:
        """Draw a 2D height field (rows, columns) in mm over the image or alone.

        Without a displayed image the call has no effect. Rendering is
        asynchronous; the color limits arrive through ``eta_overlay_rendered``.
        """
        if self._pixmap_item is None or self._qimage is None:
            return
        arr = np.asarray(eta_mm, dtype=np.float64)
        if arr.ndim != 2:
            return
        self._pixmap_item.setVisible(show_overlap)
        self._eta_render_request_id += 1
        self._prefetch_pool.start(
            _EtaOverlayRenderTask(
                self._eta_render_request_id,
                arr,
                cmap_name=cmap_name,
                opacity=opacity,
                overlap_on=show_overlap,
                background_hex=tokens.BG_PRIMARY,
                signals=self._eta_render_signals,
            )
        )

    def _on_eta_overlay_rendered(
        self,
        request_id: int,
        rgba_u8,
        vmin: float,
        vmax: float,
        cmap_name: str,
    ) -> None:
        if request_id != self._eta_render_request_id:
            return
        self._remove_item(self._eta_overlay_item)
        self._eta_overlay_item = None
        if rgba_u8 is None:
            return
        h, w = rgba_u8.shape[:2]
        qimg = QImage(rgba_u8.data, w, h, rgba_u8.strides[0], QImage.Format.Format_RGBA8888).copy()
        pixmap = QPixmap.fromImage(qimg)
        self._eta_overlay_item = self._scene.addPixmap(pixmap)
        self._eta_overlay_item.setZValue(6)
        self.eta_overlay_rendered.emit(float(vmin), float(vmax), cmap_name)

    # Display existing annotation
    def show_roi(self, row0: int, col0: int, h: int, w: int) -> None:
        self._remove_roi()

        pen = QPen(QColor("#FFD700"), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self._roi_rect = self._scene.addRect(col0, row0, w, h, pen)
        self._roi_rect.setZValue(10)

        # Dim everything outside the ROI.
        scene_rect = self._scene.sceneRect()
        if not scene_rect.isEmpty():
            path = QPainterPath()
            path.addRect(scene_rect)
            roi_path = QPainterPath()
            roi_path.addRect(col0, row0, w, h)
            path.addPath(roi_path)
            path.setFillRule(Qt.FillRule.OddEvenFill)
            self._roi_mask_item = self._scene.addPath(
                path, QPen(Qt.PenStyle.NoPen), QBrush(QColor(0, 0, 0, 150))
            )
            self._roi_mask_item.setZValue(9)

    def show_mask(self, vertices: list[list[int | float]], dilate_px: float = 0.0) -> None:
        """Replace the mask overlay with a polygon of [row, col] vertices.

        A positive ``dilate_px`` adds a band reaching that far outside the polygon.
        """
        self.clear_mask_overlay()

        if len(vertices) < 3:
            return

        pts = [QPointF(v[1], v[0]) for v in vertices]  # (row, col) to (x, y)
        poly = QPolygonF(pts)

        if dilate_px > 0:
            path = QPainterPath()
            path.addPolygon(poly)
            path.closeSubpath()
            stroker = QPainterPathStroker()
            stroker.setWidth(dilate_px * 2)
            stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
            dilate_path = stroker.createStroke(path)
            self._mask_dilate_item = self._scene.addPath(
                dilate_path, QPen(Qt.PenStyle.NoPen), QBrush(QColor(42, 154, 184, 80))
            )
            self._mask_dilate_item.setZValue(9)

        pen = QPen(QColor("#2A9AB8"), 2.0)
        pen.setCosmetic(True)
        self._mask_poly = self._scene.addPolygon(poly, pen, QBrush(QColor(42, 154, 184, 40)))
        self._mask_poly.setZValue(10)
        for i, v in enumerate(vertices[:4]):
            handle = _Handle(v[1], v[0], i, "#2A9AB8")
            self._scene.addItem(handle)
            self._handles.append(handle)

    def show_binary_mask(
        self,
        mask: np.ndarray,
        dilate_px: int = 0,
        *,
        compute_mask: np.ndarray | None = None,
    ) -> None:
        """Overlay a binary mask (rows, columns) and the wider mask used in computation.

        The latter is ``compute_mask``, or ``mask`` if omitted, dilated by
        ``dilate_px``; its extra pixels are drawn in a second colour. Raises
        ValueError if ``mask`` is not 2D or the shapes differ.
        """
        arr = np.asarray(mask, dtype=bool)
        if arr.ndim != 2:
            raise ValueError("binary mask overlay must be two-dimensional")
        self._remove_item(self._binary_mask_item)
        self._binary_mask_item = None
        if not arr.any():
            return
        rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
        base = arr if compute_mask is None else np.asarray(compute_mask, dtype=bool)
        if base.shape != arr.shape:
            raise ValueError("compute mask overlay must match the raw mask shape")
        radius = max(0, int(dilate_px))
        if radius:
            from skimage.morphology import dilation, disk

            base = dilation(base, disk(radius))
        rgba[base & ~arr] = (214, 125, 70, 100)
        rgba[arr] = (42, 154, 184, 115)
        image = QImage(
            rgba.data,
            arr.shape[1],
            arr.shape[0],
            int(rgba.strides[0]),
            QImage.Format.Format_RGBA8888,
        ).copy()
        self._binary_mask_item = self._scene.addPixmap(QPixmap.fromImage(image))
        self._binary_mask_item.setZValue(8)

    # Zoom and keyboard
    def wheelEvent(self, event: QWheelEvent | None) -> None:
        if event is None:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self._zoom_factor *= factor
        self.scale(factor, factor)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is None:
            return
        mod = event.modifiers()
        key = event.key()
        if mod == Qt.KeyboardModifier.ControlModifier:
            if key in (Qt.Key.Key_Equal, Qt.Key.Key_Plus):
                self.scale(1.15, 1.15)
                self._zoom_factor *= 1.15
                return
            elif key == Qt.Key.Key_Minus:
                self.scale(1 / 1.15, 1 / 1.15)
                self._zoom_factor /= 1.15
                return
            elif key == Qt.Key.Key_0:
                self.fit_in_view()
                return
            elif key == Qt.Key.Key_Z:
                self._undo_last_point()
                return
        if key == Qt.Key.Key_Escape:
            was_drawing = self._mode != AnnotationMode.NONE
            self.set_annotation_mode(AnnotationMode.NONE)
            if was_drawing:
                self.annotation_cancelled.emit()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._mode == AnnotationMode.EDGE:
            self._complete_edge_if_ready()
            return
        super().keyPressEvent(event)

    # Mouse input
    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        # Right-click closes an edge polygon; in other modes it undoes a point.
        if event.button() == Qt.MouseButton.RightButton and self._mode != AnnotationMode.NONE:
            if self._mode == AnnotationMode.EDGE:
                self._complete_edge_if_ready()
                return
            self._undo_last_point()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._mode != AnnotationMode.NONE:
            scene_pos = self.mapToScene(event.position().toPoint())
            self._place_point(scene_pos)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(int(self.horizontalScrollBar().value() - delta.x()))
            self.verticalScrollBar().setValue(int(self.verticalScrollBar().value() - delta.y()))
            return

        scene_pos = self.mapToScene(event.position().toPoint())

        if self._qimage and self._pixmap_item:
            x, y = int(scene_pos.x()), int(scene_pos.y())
            if 0 <= x < self._qimage.width() and 0 <= y < self._qimage.height():
                c = self._qimage.pixelColor(x, y)
                gray = int(0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue())
                self.pixel_hovered.emit(y, x, gray)

        if self.crosshair_enabled and self._pixmap_item:
            self._update_crosshair(scene_pos)

        if self._mode != AnnotationMode.NONE and self._click_points:
            self._update_preview_line(scene_pos)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = False
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if self._mode != AnnotationMode.NONE
                else Qt.CursorShape.ArrowCursor
            )
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        if self._mode == AnnotationMode.EDGE:
            self._complete_edge_if_ready()
            return
        if self._mode == AnnotationMode.NONE:
            self.fit_in_view()

    # Point placement
    def _place_point(self, scene_pos: QPointF) -> None:
        row, col = int(scene_pos.y()), int(scene_pos.x())
        self._click_points.append(scene_pos)
        idx = len(self._click_points) - 1

        color = "#FFD700" if self._mode == AnnotationMode.ROI else "#2A9AB8"
        handle = _Handle(scene_pos.x(), scene_pos.y(), idx, color)
        self._scene.addItem(handle)
        self._handles.append(handle)

        if idx > 0:
            prev = self._click_points[idx - 1]
            pen = QPen(QColor(color), 1.5)
            pen.setCosmetic(True)
            ln = self._scene.addLine(prev.x(), prev.y(), scene_pos.x(), scene_pos.y(), pen)
            ln.setZValue(15)
            self._preview_lines.append(ln)

        self.point_placed.emit(idx, row, col)

        if self._mode == AnnotationMode.ROI and len(self._click_points) == 2:
            self._complete_roi()
        elif self._mode == AnnotationMode.MASK and len(self._click_points) == 4:
            self._complete_mask()

    def _undo_last_point(self) -> None:
        if not self._click_points:
            return
        self._click_points.pop()
        if self._handles:
            self._remove_item(self._handles.pop())
        if self._preview_lines:
            self._remove_item(self._preview_lines.pop())
        self._remove_cursor_line()

    def _remove_cursor_line(self) -> None:
        self._remove_item(self._cursor_line)
        self._cursor_line = None

    def _update_preview_line(self, cursor_pos: QPointF) -> None:
        """Draw a dashed line from the last point to the cursor."""
        self._remove_cursor_line()
        last = self._click_points[-1]
        color = "#FFD700" if self._mode == AnnotationMode.ROI else "#2A9AB8"
        pen = QPen(QColor(color), 1.0, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self._cursor_line = self._scene.addLine(
            last.x(), last.y(), cursor_pos.x(), cursor_pos.y(), pen
        )
        self._cursor_line.setZValue(15)

    # Completion
    def _complete_roi(self) -> None:
        image = self._scene.sceneRect()
        roi = QRectF(*self._click_points).normalized().intersected(image)
        row0, col0 = int(roi.top()), int(roi.left())
        h, w = int(roi.bottom()) - row0, int(roi.right()) - col0
        if h < 1 or w < 1:
            self._undo_last_point()  # such as an accidental double click
            return

        self.set_annotation_mode(AnnotationMode.NONE)

        self.show_roi(row0, col0, h, w)

        self.roi_completed.emit(row0, col0, h, w)

    def _complete_mask(self) -> None:
        # Order: front-left, front-right, back-right, back-left.
        verts = [[int(p.y()), int(p.x())] for p in self._click_points]

        # Forward points from the back-edge midpoint to the front-edge midpoint.
        cy_front = (verts[0][0] + verts[1][0]) / 2.0
        cx_front = (verts[0][1] + verts[1][1]) / 2.0
        cy_back = (verts[2][0] + verts[3][0]) / 2.0
        cx_back = (verts[2][1] + verts[3][1]) / 2.0
        dy = cy_front - cy_back
        dx = cx_front - cx_back
        length = math.sqrt(dy * dy + dx * dx)
        if length > 0:
            fwd = [round(dy / length, 4), round(dx / length, 4)]
        else:
            fwd = [0.0, 0.0]

        self.set_annotation_mode(AnnotationMode.NONE)

        self.show_mask(verts)

        self.mask_completed.emit(verts, fwd)

    def _complete_edge_if_ready(self) -> None:
        if len(self._click_points) < 3:
            return
        self._complete_edge()

    def _complete_edge(self) -> None:
        verts = [[int(p.y()), int(p.x())] for p in self._click_points]

        self.set_annotation_mode(AnnotationMode.NONE)

        self.show_mask(verts)
        self.edge_completed.emit(verts)

    # Crosshair
    def _update_crosshair(self, scene_pos: QPointF) -> None:
        rect = self._scene.sceneRect()
        if rect.isEmpty():
            return
        x, y = scene_pos.x(), scene_pos.y()

        if self._crosshair_h is None:
            self._crosshair_h = self._scene.addLine(rect.left(), y, rect.right(), y, self._ch_pen)
            self._crosshair_h.setZValue(30)
        else:
            self._crosshair_h.setLine(rect.left(), y, rect.right(), y)

        if self._crosshair_v is None:
            self._crosshair_v = self._scene.addLine(x, rect.top(), x, rect.bottom(), self._ch_pen)
            self._crosshair_v.setZValue(30)
        else:
            self._crosshair_v.setLine(x, rect.top(), x, rect.bottom())

    def _remove_crosshair(self) -> None:
        self._remove_item(self._crosshair_h)
        self._remove_item(self._crosshair_v)
        self._crosshair_h = None
        self._crosshair_v = None


class PreviewWidget(QWidget):
    """Central preview: image viewer, frame slider and annotation signals.

    Signals:
        frame_changed(int): slider position.
        pixel_hovered(int, int, int): row, col, gray level.
        roi_completed(int, int, int, int): row0, col0, height, width.
        mask_completed(list, list): four [row, col] vertices, forward [dy, dx].
        edge_completed(list): [row, col] vertices.
        point_placed(int, int, int): zero-based point index, row, col.
        image_displayed(str, int, int): path, width, height in pixels.
    """

    frame_changed = pyqtSignal(int)
    pixel_hovered = pyqtSignal(int, int, int)
    roi_completed = pyqtSignal(int, int, int, int)
    mask_completed = pyqtSignal(list, list)
    edge_completed = pyqtSignal(list)
    annotation_cancelled = pyqtSignal()
    point_placed = pyqtSignal(int, int, int)
    export_png_requested = pyqtSignal()
    image_displayed = pyqtSignal(str, int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._frame_count = 0
        self._eta_state: dict | None = None
        self._colorbar_on = False
        self._setup_ui()
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Image view
        self._view = _ImageView(self)
        self._view.pixel_hovered.connect(self.pixel_hovered)
        self._view.roi_completed.connect(self.roi_completed)
        self._view.mask_completed.connect(self.mask_completed)
        self._view.edge_completed.connect(self.edge_completed)
        self._view.annotation_cancelled.connect(self.annotation_cancelled)
        self._view.point_placed.connect(self.point_placed)
        self._view.eta_overlay_rendered.connect(self._on_eta_overlay_rendered)
        self._view.image_displayed.connect(self.image_displayed)
        layout.addWidget(self._view, 1)

        # Colorbar strip
        self._colorbar_label = QLabel()
        self._colorbar_label.setFixedHeight(52)
        self._colorbar_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._colorbar_label.setScaledContents(False)
        self._colorbar_label.setVisible(False)
        layout.addWidget(self._colorbar_label)

        # Frame slider bar
        self._slider_bar = QWidget()
        self._slider_bar.setObjectName("frameSliderBar")
        sl = QHBoxLayout(self._slider_bar)
        sl.setContentsMargins(8, 2, 8, 2)
        sl.setSpacing(6)

        self._frame_label = QLabel("Frame:")
        sl.addWidget(self._frame_label)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider_changed)
        sl.addWidget(self._slider, 1)

        self._index_label = QLabel("0 / 0")
        self._index_label.setFixedWidth(80)
        self._index_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        sl.addWidget(self._index_label)

        self._slider_bar.setVisible(False)
        layout.addWidget(self._slider_bar)

    def _apply_theme(self) -> None:
        self.setStyleSheet(f"background: {tokens.BG_PRIMARY};")
        self._colorbar_label.setStyleSheet(f"background: {tokens.BG_SECONDARY};")
        self._slider_bar.setStyleSheet(
            f"#frameSliderBar {{ background: {tokens.BG_SECONDARY}; "
            f"border-top: 1px solid {tokens.BORDER_SUBTLE}; }}"
        )
        self._frame_label.setStyleSheet(
            f"background: transparent; font-size: 11px; color: {tokens.TEXT_SECONDARY};"
        )
        self._index_label.setStyleSheet(
            f"background: transparent; font-size: 11px; "
            f"font-family: {tokens.FONT_MONO}; color: {tokens.TEXT_SECONDARY};"
        )
        if self._colorbar_on and self._eta_state:
            self._render_colorbar(**self._eta_state)

    # Public API
    def set_image(self, path: Path | str) -> None:
        self._view.set_image(path)

    def set_image_async(self, path: Path | str) -> bool:
        return self._view.set_image_async(path)

    def prefetch_images(self, paths: list[Path | str]) -> None:
        self._view.prefetch_images(paths)

    def current_image_size(self) -> tuple[int, int] | None:
        return self._view.current_image_size()

    def start_roi_mode(self) -> None:
        """Start two-click ROI annotation."""
        self._view.set_annotation_mode(AnnotationMode.ROI)

    def start_mask_mode(self) -> None:
        """Start four-click mask annotation (FL, FR, BR, BL)."""
        self._view.set_annotation_mode(AnnotationMode.MASK)

    def start_edge_mode(self) -> None:
        """Start polygon annotation; right-click, double-click or Enter finishes."""
        self._view.set_annotation_mode(AnnotationMode.EDGE)

    def cancel_annotation(self) -> None:
        was_drawing = self._view._mode != AnnotationMode.NONE
        self._view.set_annotation_mode(AnnotationMode.NONE)
        if was_drawing:
            self.annotation_cancelled.emit()

    def show_roi(self, row0: int, col0: int, h: int, w: int) -> None:
        self._view.show_roi(row0, col0, h, w)

    def show_mask(self, vertices: list[list[int | float]], dilate_px: float = 0.0) -> None:
        self._view.show_mask(vertices, dilate_px)

    def show_binary_mask(
        self,
        mask: np.ndarray,
        dilate_px: int = 0,
        *,
        compute_mask: np.ndarray | None = None,
    ) -> None:
        self._view.show_binary_mask(mask, dilate_px, compute_mask=compute_mask)

    def show_eta_overlay(
        self,
        eta_mm: np.ndarray,
        *,
        opacity: float = 0.55,
        cmap_name: str = "RdBu_r",
        show_overlap: bool = True,
    ) -> None:
        self._view.show_eta_overlay(
            eta_mm, opacity=opacity, cmap_name=cmap_name, show_overlap=show_overlap
        )

    def _on_eta_overlay_rendered(self, vmin: float, vmax: float, cmap_name: str) -> None:
        self._eta_state = {"vmin": vmin, "vmax": vmax, "cmap_name": cmap_name}
        if self._colorbar_on:
            self._render_colorbar(vmin, vmax, cmap_name)
            self._colorbar_label.setVisible(True)

    def clear_eta_overlay(self) -> None:
        """Remove the η overlay and colorbar, keeping the ROI and mask."""
        self._view.clear_eta_overlay()
        self._eta_state = None
        self._colorbar_label.setVisible(False)
        self._colorbar_label.clear()

    def clear_overlays(self) -> None:
        self._view.clear_overlays()
        self._eta_state = None
        self._colorbar_label.setVisible(False)
        self._colorbar_label.clear()

    def clear_mask_overlay(self) -> None:
        """Remove the body-mask overlays, keeping the ROI and η display."""
        self._view.clear_mask_overlay()

    def _render_colorbar(self, vmin: float, vmax: float, cmap_name: str) -> None:
        try:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            from matplotlib.figure import Figure

            from openfcd.gui import tokens as _tok

            bg_hex = _tok.BG_SECONDARY
            fg_hex = _tok.TEXT_SECONDARY

            dpr = float(self.devicePixelRatioF() or 1.0)
            label_w_px = max(self._colorbar_label.width(), 600)
            label_h_px = max(self._colorbar_label.height(), 52)

            dpi = 110.0
            fig_w_in = label_w_px / dpi
            fig_h_in = label_h_px / dpi

            fig = Figure(figsize=(fig_w_in, fig_h_in), dpi=dpi)
            fig.patch.set_facecolor(bg_hex)
            ax = fig.add_axes([0.04, 0.48, 0.86, 0.30])
            ax.set_facecolor(bg_hex)
            sm = ScalarMappable(cmap=cmap_name, norm=Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            fig.colorbar(sm, cax=ax, orientation="horizontal")
            # The strip is too low for a label below the ticks.
            fig.text(0.915, 0.63, "η (mm)", color=fg_hex, fontsize=9, va="center")
            ax.tick_params(labelsize=8, colors=fg_hex)
            for spine in ax.spines.values():
                spine.set_edgecolor(fg_hex)

            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                facecolor=fig.get_facecolor(),
                dpi=dpi * dpr,
            )
            buf.seek(0)
            qimg = QImage()
            qimg.loadFromData(buf.read())
            qimg.setDevicePixelRatio(dpr)
            self._colorbar_label.setPixmap(QPixmap.fromImage(qimg))
        except Exception:
            pass

    def set_colorbar(self, val: bool) -> None:
        """Show or hide the colorbar of the η overlay."""
        self._colorbar_on = val
        if val and self._eta_state:
            self._render_colorbar(**self._eta_state)
        self._colorbar_label.setVisible(val and self._eta_state is not None)

    def setup_slider(self, frame_count: int, current: int = 0) -> None:
        self._frame_count = frame_count
        if frame_count > 1:
            self._slider.setMaximum(frame_count - 1)
            self._slider.setValue(current)
            self._index_label.setText(f"{current + 1} / {frame_count}")
            self._slider_bar.setVisible(True)
        else:
            self._slider_bar.setVisible(False)

    def set_slider_value(self, index: int) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(index)
        self._index_label.setText(f"{index + 1} / {self._frame_count}")
        self._slider.blockSignals(False)

    def restore_full_slider(self, total_frames: int) -> None:
        """Restore the full frame range after leaving a scene."""
        if total_frames > 0:
            self._slider.blockSignals(True)
            self._slider.setRange(0, total_frames - 1)
            self._slider.blockSignals(False)
            self._slider.setVisible(total_frames > 1)

    def _on_slider_changed(self, value: int) -> None:
        self._index_label.setText(f"{value + 1} / {self._frame_count}")
        self.frame_changed.emit(value)

    def contextMenuEvent(self, event) -> None:
        from PyQt6.QtWidgets import QMenu

        menu = QMenu(self)
        menu.addAction("Export PNG…", lambda: self.export_png_requested.emit())
        menu.exec(event.globalPos())
