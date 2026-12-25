"""Profile scene: line annotation, composite preview and wave-segment table.

Full-figure repaints go through one path: ``_request_render`` starts a debounce
timer, ``_do_render`` runs when it fires and calls ``__show_chart``. The
name mangling and the assertion on ``_render_state`` keep other code from
repainting directly. Statistics and segment updates (``_recompute_live_stats``)
redraw overlay artists on the existing axes and never clear or add axes.
"""

from __future__ import annotations

import collections
import logging
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QPoint, QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from openfcd.gui import tokens
from openfcd.gui.controllers.run_result_loader import latest_run_with_results

__all__ = ["ProfileSceneView"]

_logger = logging.getLogger(__name__)


# Colours assigned to wave segments. Defined here so scenes need not import
# from controllers.
_COLOR_CYCLE: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)


class _ProfileFrameWorker(QThread):
    """Read one eta frame and its spatial calibration off the GUI thread."""

    result_ready = pyqtSignal(object)

    def __init__(
        self,
        project_path: Path,
        run_id: str,
        frame_pos: int,
        frame_idx: int,
        generation: int,
        request_id: int,
        run_manifest: dict | None,
        project_model: object | None,
    ) -> None:
        super().__init__()
        self._project_path = project_path
        self._run_id = str(run_id)
        self._frame_pos = int(frame_pos)
        self._frame_idx = int(frame_idx)
        self._generation = int(generation)
        self._request_id = int(request_id)
        self._run_manifest = run_manifest
        self._project_model = project_model

    def run(self) -> None:
        eta = None
        frame_name = None
        calibration = None
        error = None
        try:
            if self.isInterruptionRequested():
                return
            from openfcd.core.profile import resolve_spatial_calibration
            from openfcd.io.result import HDF5ResultStore

            h5_path = self._project_path / "runs" / self._run_id / "results.h5"
            store = HDF5ResultStore.open(h5_path, "r")
            try:
                eta = np.asarray(store.read_frame("default", self._frame_idx), dtype=np.float64)
                if eta.ndim != 2 or eta.size <= 1:
                    raise ValueError("the run stored no height field for it")
                attrs = store.read_frame_attrs("default", self._frame_idx)
                frame_path = attrs.get("frame_path")
                if frame_path:
                    frame_name = Path(str(frame_path)).name
                calibration = resolve_spatial_calibration(
                    store,
                    "default",
                    self._frame_idx,
                    self._run_manifest,
                    self._project_model,
                )
            finally:
                store.close()
        except Exception as exc:
            eta = None
            error = str(exc)
        if self.isInterruptionRequested():
            return
        self.result_ready.emit(
            {
                "generation": self._generation,
                "request_id": self._request_id,
                "frame_pos": self._frame_pos,
                "frame_idx": self._frame_idx,
                "eta": eta,
                "frame_name": frame_name,
                "calibration": calibration,
                "error": error,
            }
        )


def widget_to_rowcol(
    pos: QPoint,
    image_shape: tuple[int, int],
    image_rect: QRectF,
) -> tuple[float, float] | None:
    """Convert a widget position to (row, col) image pixels, or None if outside."""
    h, w = image_shape
    if not image_rect.contains(float(pos.x()), float(pos.y())):
        return None
    col = (pos.x() - image_rect.left()) / image_rect.width() * (w - 1)
    row = (pos.y() - image_rect.top()) / image_rect.height() * (h - 1)
    return (
        float(np.clip(row, 0, h - 1)),
        float(np.clip(col, 0, w - 1)),
    )


def rowcol_to_widget(
    point: tuple[float, float],
    image_shape: tuple[int, int],
    image_rect: QRectF,
) -> QPoint:
    """Convert (row, col) image pixels to a widget position."""
    h, w = image_shape
    row, col = point
    x = image_rect.left() + (col / max(1, w - 1)) * image_rect.width()
    y = image_rect.top() + (row / max(1, h - 1)) * image_rect.height()
    return QPoint(int(round(x)), int(round(y)))


class _LineAnnotator(QWidget):
    """Image canvas on which one profile line is drawn by dragging."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._image: np.ndarray | None = None
        self._message = ""
        self._pixmap: QPixmap | None = None
        self._image_rect = QRectF()
        self._line_start: QPoint | None = None
        self._line_end: QPoint | None = None
        self._drawing = False
        self._line_committed: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.setMinimumSize(200, 200)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_image(self, image: np.ndarray | None, message: str = "") -> None:
        """Show ``image``, or ``message`` if there is none."""
        self._image = image
        self._message = message
        self._pixmap = self._make_pixmap(image)
        self._update_image_rect()
        self.update()

    def _make_pixmap(self, image: np.ndarray | None) -> QPixmap | None:
        if image is None or image.size == 0:
            return None
        try:
            from matplotlib import colormaps
            from matplotlib.colors import Normalize

            from openfcd.core.eta_view import (
                compute_eta_color_range,
                crop_to_valid,
            )

            color_eta = crop_to_valid(np.asarray(image, dtype=float))
            viz_stub = type(
                "_AnnotatorVizStub",
                (),
                {"eta_vmin_mm": None, "eta_vmax_mm": None},
            )()
            vmin, vmax = compute_eta_color_range(color_eta, viz_stub, cmap="RdBu_r")
            norm = Normalize(vmin=vmin, vmax=vmax)
            rgba = (colormaps.get_cmap("RdBu_r")(norm(np.nan_to_num(image))) * 255).astype(np.uint8)
            rgba[~np.isfinite(image), 3] = 0
            h, w, _ = rgba.shape
            qimg = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
            return QPixmap.fromImage(qimg)
        except Exception:
            return None

    def _update_image_rect(self) -> None:
        if self._image is None:
            self._image_rect = QRectF()
            return
        h, w = self._image.shape[:2]
        if h <= 0 or w <= 0 or self.width() <= 0 or self.height() <= 0:
            self._image_rect = QRectF()
            return
        scale = min(self.width() / w, self.height() / h)
        draw_w = w * scale
        draw_h = h * scale
        self._image_rect = QRectF(
            (self.width() - draw_w) / 2,
            (self.height() - draw_h) / 2,
            draw_w,
            draw_h,
        )

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._update_image_rect()

    def _widget_to_rowcol(self, pos: QPoint) -> tuple[float, float] | None:
        if self._image is None or self._image_rect.isEmpty():
            return None
        return widget_to_rowcol(pos, self._image.shape[:2], self._image_rect)

    def _rowcol_to_widget(self, point: tuple[float, float]) -> QPoint:
        if self._image is None or self._image_rect.isEmpty():
            return QPoint(int(point[1]), int(point[0]))
        return rowcol_to_widget(point, self._image.shape[:2], self._image_rect)

    def set_committed_line(self, line: tuple | None) -> None:
        if line is None:
            self._line_committed = None
        else:
            p0, p1 = line
            self._line_committed = ((float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1])))
        self.update()

    def clear_line(self) -> None:
        self._line_committed = None
        self._line_start = None
        self._line_end = None
        self.update()

    def current_line_rowcol(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        if self._line_committed is None:
            return None
        return self._line_committed

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if (
            ev.button() == Qt.MouseButton.LeftButton
            and self._widget_to_rowcol(ev.pos()) is not None
        ):
            self._drawing = True
            self._line_start = ev.pos()
            self._line_end = ev.pos()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._drawing:
            self._line_end = ev.pos()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if self._drawing and ev.button() == Qt.MouseButton.LeftButton:
            self._drawing = False
            if self._line_start and self._line_end:
                p0 = self._widget_to_rowcol(self._line_start)
                p1 = self._widget_to_rowcol(self._line_end)
                if p0 is not None and p1 is not None:
                    self._line_committed = (p0, p1)
            self.update()

    def keyPressEvent(self, ev) -> None:
        if ev.key() == Qt.Key.Key_Escape:
            self.clear_line()

    def paintEvent(self, ev) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(tokens.BG_TERTIARY))
        if self._pixmap is not None and not self._image_rect.isEmpty():
            painter.drawPixmap(self._image_rect, self._pixmap, QRectF(self._pixmap.rect()))
        else:
            painter.setPen(QColor(tokens.TEXT_MUTED))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._message,
            )

        line = None
        if self._drawing and self._line_start and self._line_end:
            line = (self._line_start, self._line_end)
        elif self._line_committed:
            line = (
                self._rowcol_to_widget(self._line_committed[0]),
                self._rowcol_to_widget(self._line_committed[1]),
            )

        if line:
            pen = QPen(QColor(tokens.ACCENT_CLAY), 2, Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            painter.drawLine(line[0], line[1])
            painter.setBrush(QColor(tokens.ACCENT_CLAY))
            for p in line:
                painter.drawEllipse(p, 5, 5)


class ProfileSceneView(QWidget):
    """Composite profile figure with a wave-segment table and segment picking."""

    scene_changed = pyqtSignal(object)

    # Debounce window for coalescing render requests.
    _RENDER_DEBOUNCE_MS: int = 48

    def __init__(self, parent=None, session_controller=None) -> None:
        super().__init__(parent)
        # With a session controller, the scene uses its live annotation and
        # project so unsaved edits survive scene switches. Without one, load()
        # reads them from disk.
        self._session = session_controller
        self._spec = None
        self._project_path: Path | None = None
        self._eta_frames: collections.OrderedDict[int, np.ndarray] = collections.OrderedDict()
        self._frame_names: dict[int, str] = {}
        self._frame_calibrations: dict[int, object] = {}
        self._frame_errors: dict[int, str] = {}  # frames whose read failed; not retried
        self._available_frame_indices: set[int] | None = None
        self._profile_run_id: str | None = None
        self._eta_frame_cache_limit: int = 4
        self._frame_worker: _ProfileFrameWorker | None = None
        self._queued_frame_request: tuple[int, int, int, int] | None = None
        self._loading_frame_idx: int | None = None
        self._frame_load_generation = 0
        self._frame_load_request_id = 0
        self._annotation = None
        self._project_model = None
        self._run_manifest: dict | None = None
        self._current_frame_pos = 0
        self._preferred_frame_pos: int | None = None
        self._annotating_per_frame: bool = False
        self._active_segment_idx: int | None = None

        # Matplotlib state: composite figure and hover overlay artists
        self._fig = None
        self._lower_ax = None  # the 1D profile axis (segment-collect target)
        self._hover_vline = None
        self._hover_text = None
        self._segment_patches: list = []
        self._peak_artists: list = []  # scatter artists for peaks/troughs
        self._pending_first_x: float | None = None
        self._live_frame_stats = None  # FrameWaveStats | None
        # Render state machine: coalesces requests from several sources into
        # one debounced repaint. All of it runs on the GUI thread, so no lock is
        # needed; background threads must reach _request_render through queued
        # signals.
        self._render_state: str = "idle"  # ∈ {"idle", "scheduled", "rendering"}
        self._pending_render_dirty: bool = False
        self._render_dirty_rearm_count: int = 0
        self._render_state_log: collections.deque = collections.deque(maxlen=64)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(12, 6, 12, 6)
        self._title = QLabel("Profile")
        hl.addWidget(self._title)
        hl.addStretch()
        self._btn_edit = QPushButton("Edit Lines")
        self._btn_edit.setFixedHeight(24)
        self._btn_edit.clicked.connect(self._enter_annotation)
        hl.addWidget(self._btn_edit)
        self._btn_done = QPushButton("Done")
        self._btn_done.setFixedHeight(24)
        self._btn_done.clicked.connect(self._finish_annotation)
        self._btn_done.setVisible(False)
        hl.addWidget(self._btn_done)
        self._btn_collect = QPushButton("Add Segment")
        self._btn_collect.setFixedHeight(24)
        self._btn_collect.setCheckable(True)
        self._btn_collect.setToolTip("Mark a wave segment by clicking its two ends on the profile")
        self._btn_collect.toggled.connect(self._on_collect_toggled)
        hl.addWidget(self._btn_collect)
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet(f"color: {tokens.TEXT_SECONDARY}; font-size: 11px;")
        self._status_lbl.setVisible(False)
        hl.addWidget(self._status_lbl)
        layout.addWidget(header)

        # Body pages: 0 = chart and table splitter, 1 = line annotator.
        self._mode_stack = QStackedWidget()
        layout.addWidget(self._mode_stack, 1)

        # Page 0: composite figure above the wave-segment table.
        self._chart_widget = QSplitter(Qt.Orientation.Vertical)
        self._chart_widget.setChildrenCollapsible(False)
        self._fig_panel = self._make_chart_widget()
        self._chart_widget.addWidget(self._fig_panel)

        from openfcd.gui.panels.wave_stats_table import WaveStatsTablePanel

        self._table_panel = WaveStatsTablePanel()
        self._table_panel.segmentClicked.connect(self._on_table_row_clicked)
        self._table_panel.segmentEdited.connect(self._on_table_segment_edited)
        self._table_panel.segmentDeleted.connect(self._on_table_segment_deleted)
        self._table_panel.visibilityToggled.connect(self._on_table_visibility_toggled)
        self._table_panel.copyPreviousFrameRequested.connect(self._on_copy_previous_frame_segments)
        self._chart_widget.addWidget(self._table_panel)
        self._chart_widget.setStretchFactor(0, 3)
        self._chart_widget.setStretchFactor(1, 1)

        self._mode_stack.addWidget(self._chart_widget)  # 0

        self._annotator = _LineAnnotator()
        self._mode_stack.addWidget(self._annotator)  # 1

        slider_row = QWidget()
        sr = QHBoxLayout(slider_row)
        sr.setContentsMargins(12, 4, 12, 4)
        self._slider_lbl = QLabel("frame 0/0")
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(self._RENDER_DEBOUNCE_MS)
        self._pending_idx = 0
        self._render_timer.timeout.connect(self._do_render)
        self._slider.valueChanged.connect(self._on_slider_moved)
        sr.addWidget(self._slider_lbl)
        sr.addWidget(self._slider, 1)
        layout.addWidget(slider_row)

    # chart widget

    def _make_chart_widget(self) -> QWidget:
        container = QWidget()
        vl = QVBoxLayout(container)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(0)
        try:
            from matplotlib.figure import Figure

            from openfcd.gui.widgets.mpl_canvas import CompactCanvas

            fig = Figure(figsize=(8.6, 4.2))
            self._ax = fig.add_subplot(111)
            canvas = CompactCanvas(fig)
            canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            canvas.setMinimumHeight(400)
            canvas.updateGeometry()
            self._fig = fig

            # Hover readout and segment picking.
            try:
                canvas.mpl_connect("motion_notify_event", self._on_mpl_motion)
                canvas.mpl_connect("button_press_event", self._on_mpl_click)
            except Exception:
                pass

            vl.addWidget(canvas, 1)
            return container
        except ImportError:
            self._ax = None
            self._fig = None
            lbl = QLabel("matplotlib not available")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            vl.addWidget(lbl)
            return container

    # lifecycle

    def load(self, spec, project_path: Path) -> None:
        """Bind the scene spec and show its composite figure.

        If the preferred frame has a profile line, it is shown. Otherwise the line
        annotator opens on the first frame without a line, if there is one.
        """
        self._spec = spec
        self._project_path = project_path
        self._title.setText(f"Profile — {spec.name}")
        self._load_eta_frames()
        n = len(spec.frame_indices)
        self._slider.setMaximum(max(0, n - 1))
        initial_pos = 0
        if self._preferred_frame_pos is not None:
            initial_pos = max(0, min(self._preferred_frame_pos, max(0, n - 1)))
        self._set_frame_pos(initial_pos)
        self._slider.setVisible(n > 1)
        self._mode_stack.setCurrentIndex(0)
        self._btn_done.setVisible(False)
        self._btn_edit.setVisible(True)
        self._table_panel.set_annotation(self._annotation)
        self._sync_table_current_frame()
        missing_pos = self._first_missing_line_pos()
        keeps_frame = (
            self._preferred_frame_pos is not None
            and self._get_line_for_pos(initial_pos) is not None
        )
        if missing_pos is not None and not keeps_frame:
            self._set_frame_pos(missing_pos)
            self._enter_annotation()
        else:
            self._request_render(self._current_frame_pos)

    def _load_eta_frames(self) -> None:
        self._frame_load_generation += 1
        self._retire_frame_worker()
        self._eta_frames = collections.OrderedDict()
        self._frame_names = {}
        self._frame_calibrations = {}
        self._frame_errors = {}
        self._available_frame_indices = None
        self._profile_run_id = None
        self._loading_frame_idx = None
        self._queued_frame_request = None
        spec = self._spec
        if spec is None or not self._project_path:
            # The session properties return None when nothing is open.
            self._annotation = self._session.annotation if self._session else None
            self._project_model = self._session.project if self._session else None
            self._run_manifest = None
            return
        # Prefer the session's in-memory copies; otherwise read them from disk.
        if self._session is not None:
            self._annotation = self._session.annotation
            self._project_model = self._session.project
        else:
            self._annotation = None
            self._project_model = None
            try:
                from openfcd.io.store import FileSessionStore

                session = FileSessionStore.open(self._project_path, read_only=True)
                try:
                    self._annotation = session.annotation
                    self._project_model = session.project
                finally:
                    session.close()
            except Exception:
                pass
        # Runs are immutable snapshots, so the manifest is read from disk.
        self._run_manifest = None
        try:
            from openfcd.io.store import FileSessionStore

            session = FileSessionStore.open(self._project_path, read_only=True)
            try:
                run_id_for_manifest = spec.run_id or latest_run_with_results(self._project_path)
                self._run_manifest = next(
                    (r for r in session.list_runs() if r.get("run_id") == run_id_for_manifest),
                    None,
                )
            finally:
                session.close()
        except Exception:
            self._run_manifest = None
        run_id = spec.run_id or latest_run_with_results(self._project_path)
        if run_id is None:
            return
        h5_path = self._project_path / "runs" / run_id / "results.h5"
        if not h5_path.exists():
            return
        self._profile_run_id = run_id
        from openfcd.io.result import HDF5ResultStore

        try:
            store = HDF5ResultStore.open(h5_path, "r")
            try:
                self._available_frame_indices = set(store.list_frames("default"))
            finally:
                store.close()
        except Exception:
            self._available_frame_indices = None

    def _ensure_frame_loaded(self, frame_idx: int | None) -> np.ndarray | None:
        """Return the cached eta frame, or None, without reading HDF5.

        Scenes can span thousands of frames, so they are loaded on demand by
        ``_request_frame_load`` to keep HDF5 reads off the GUI thread.
        """
        if frame_idx is None:
            return None
        if frame_idx in self._eta_frames:
            self._eta_frames.move_to_end(frame_idx)
            return self._eta_frames[frame_idx]
        return None

    def _can_load_frame(self, frame_idx: int | None) -> bool:
        if frame_idx is None:
            return False
        if (
            self._project_path is None
            or self._profile_run_id is None
            or frame_idx in self._frame_errors
            or (
                self._available_frame_indices is not None
                and frame_idx not in self._available_frame_indices
            )
        ):
            return False
        h5_path = self._project_path / "runs" / self._profile_run_id / "results.h5"
        return h5_path.exists()

    def _cache_frame(
        self,
        frame_idx: int,
        eta: np.ndarray,
        frame_name: str | None,
        calibration: object | None,
    ) -> None:
        self._eta_frames[frame_idx] = eta
        self._eta_frames.move_to_end(frame_idx)
        if frame_name:
            self._frame_names[frame_idx] = frame_name
        if calibration is not None:
            self._frame_calibrations[frame_idx] = calibration
        while len(self._eta_frames) > self._eta_frame_cache_limit:
            self._eta_frames.popitem(last=False)

    def _request_frame_load(self, frame_pos: int, frame_idx: int | None) -> None:
        if (
            frame_idx is None
            or frame_idx in self._eta_frames
            or not self._can_load_frame(frame_idx)
        ):
            return
        self._frame_load_request_id += 1
        if self._frame_worker is not None and self._frame_worker.isRunning():
            self._queued_frame_request = (
                self._frame_load_generation,
                self._frame_load_request_id,
                int(frame_pos),
                int(frame_idx),
            )
            self._loading_frame_idx = int(frame_idx)
            return
        self._start_frame_worker(
            self._frame_load_generation,
            self._frame_load_request_id,
            int(frame_pos),
            int(frame_idx),
        )

    def _start_frame_worker(
        self,
        generation: int,
        request_id: int,
        frame_pos: int,
        frame_idx: int,
    ) -> None:
        if self._project_path is None or self._profile_run_id is None:
            return
        self._loading_frame_idx = int(frame_idx)
        worker = _ProfileFrameWorker(
            self._project_path,
            self._profile_run_id,
            frame_pos,
            frame_idx,
            generation,
            request_id,
            self._run_manifest,
            self._project_model,
        )
        self._frame_worker = worker
        worker.result_ready.connect(self._on_frame_loaded)
        worker.finished.connect(lambda worker=worker: self._on_frame_worker_finished(worker))
        worker.start()

    def _start_queued_frame_request(self) -> None:
        if self._frame_worker is not None or self._queued_frame_request is None:
            return
        generation, request_id, frame_pos, frame_idx = self._queued_frame_request
        self._queued_frame_request = None
        if generation != self._frame_load_generation:
            return
        if frame_idx in self._eta_frames:
            if frame_pos == self._current_frame_pos:
                self._request_render(frame_pos)
            return
        self._start_frame_worker(generation, request_id, frame_pos, frame_idx)

    def _on_frame_loaded(self, payload: dict) -> None:
        if int(payload.get("generation", -1)) != self._frame_load_generation:
            return
        frame_idx = int(payload.get("frame_idx", -1))
        eta = payload.get("eta")
        if eta is not None:
            self._cache_frame(
                frame_idx,
                np.asarray(eta, dtype=np.float64),
                payload.get("frame_name"),
                payload.get("calibration"),
            )
        else:
            self._frame_errors[frame_idx] = str(payload.get("error") or "unknown error")
        if frame_idx == self._loading_frame_idx:
            self._loading_frame_idx = None
        if int(payload.get("request_id", -1)) != self._frame_load_request_id:
            return
        frame_pos = int(payload.get("frame_pos", -1))
        if frame_pos != self._current_frame_pos:
            return
        if self._mode_stack.currentIndex() == 0:
            self._request_render(frame_pos)
        else:
            self._show_annotator_frame(frame_pos)

    def _retire_frame_worker(self) -> None:
        self._queued_frame_request = None
        if self._frame_worker is not None:
            self._frame_worker.requestInterruption()

    def _on_frame_worker_finished(self, worker: _ProfileFrameWorker) -> None:
        if worker is self._frame_worker:
            self._frame_worker = None
        worker.deleteLater()
        self._start_queued_frame_request()

    def _on_slider_moved(self, idx: int) -> None:
        # Update the label at once; the repaint is debounced.
        self._current_frame_pos = idx
        self._leave_collect_mode()
        total = len(self._spec.frame_indices) if self._spec is not None else 0
        self._slider_lbl.setText(f"frame {idx}/{max(0, total - 1)}")
        self._request_render(idx)

    def _do_render(self) -> None:
        """Run the pending repaint when the debounce timer fires.

        The annotator page only refreshes its image and line; the chart page enters the
        ``rendering`` state and calls ``__show_chart``.
        """
        pending = self._pending_idx
        if self._mode_stack.currentIndex() != 0:
            prev = self._render_state
            self._render_state = "idle"
            self._pending_render_dirty = False
            self._render_dirty_rearm_count = 0
            self._render_state_log.append(
                (time.monotonic(), prev, "idle", "do_render_page1_annotator")
            )
            self._show_annotator_frame(pending)
            return
        prev = self._render_state
        self._render_state = "rendering"
        self._render_state_log.append((time.monotonic(), prev, "rendering", "do_render_dispatch"))
        self.__show_chart(pending)

    def _set_frame_pos(self, pos: int) -> None:
        self._current_frame_pos = pos
        total = len(self._spec.frame_indices) if self._spec is not None else 0
        self._slider_lbl.setText(f"frame {pos}/{max(0, total - 1)}")
        if self._slider.value() != pos:
            self._slider.setValue(pos)
        self._leave_collect_mode()
        self._sync_table_current_frame()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        # Debounce resize storms. The chart is hidden on the annotator page.
        if getattr(self, "_fig", None) is not None and self._mode_stack.currentIndex() == 0:
            self._request_render(self._current_frame_pos)

    # Render state machine: single full-figure repaint entry

    def _request_render(self, pos: int) -> None:
        """Schedule a debounced full-figure repaint of slider position ``pos``.

        Call only on the GUI thread; workers must go through a queued signal.
        """
        prev = self._render_state
        if self._render_state == "idle":
            self._pending_idx = pos
            self._render_state = "scheduled"
            self._render_state_log.append(
                (time.monotonic(), prev, "scheduled", "request_render_idle")
            )
            self._render_timer.start()
        elif self._render_state == "scheduled":
            # Coalesce: keep the timer running, just refresh the target pos.
            self._pending_idx = pos
            self._render_state_log.append(
                (time.monotonic(), prev, "scheduled", "request_render_coalesce")
            )
        else:  # "rendering"
            self._pending_idx = pos
            self._pending_render_dirty = True
            self._render_state_log.append(
                (time.monotonic(), prev, "rendering", "request_render_dirty")
            )

    def _frame_idx_at(self, pos: int) -> int | None:
        if self._spec and 0 <= pos < len(self._spec.frame_indices):
            return self._spec.frame_indices[pos]
        return None

    def _first_missing_line_pos(self, start_pos: int = 0) -> int | None:
        spec = self._spec
        if spec is None:
            return None
        lines = spec.profile_lines or {}
        positions = list(range(max(0, start_pos), len(spec.frame_indices)))
        positions.extend(range(0, min(max(0, start_pos), len(spec.frame_indices))))
        for pos in positions:
            frame_idx = self._frame_idx_at(pos)
            if frame_idx is not None and frame_idx not in lines:
                return pos
        return None

    def _get_line_for_pos(self, pos: int) -> tuple | None:
        spec = self._spec
        if spec is None:
            return None
        frame_idx = self._frame_idx_at(pos)
        if frame_idx is None:
            return None
        plines = spec.profile_lines or {}
        if frame_idx in plines:
            pl = plines[frame_idx]
            return (tuple(pl.p0), tuple(pl.p1))
        return None

    def _profile_viz_params(self) -> dict:
        params = dict(self._spec.viz_params or {}) if self._spec is not None else {}
        params.pop("px_per_mm", None)
        # In preview mode the renderer keeps the figure size set by the Qt canvas
        # and ignores figure_width and figure_height. A size that differs from the
        # widget would leave uninitialized pixels in the Agg buffer.
        params["layout_mode"] = "preview"
        return params

    def __show_chart(self, pos: int) -> None:
        """Repaint the whole figure for slider position ``pos``.

        Call only in the ``rendering`` state. Nothing here may run the Qt event
        loop (``processEvents``, ``QEventLoop.exec``, modal dialogs): that would
        re-enter the state machine while the figure is half built.
        """
        # Deliberately an unconditional assert: it guards against callers that
        # bypass _request_render.
        assert self._render_state == "rendering"
        # Clear the figure and flush pending canvas events first; otherwise axes
        # rebuilt after a resize can show stale pixels on the next paint.
        if self._fig is not None:
            self._fig.clear()
            try:
                self._fig.canvas.flush_events()
            except Exception:
                pass
        try:
            if self._fig is None:
                return
            frame_idx = self._frame_idx_at(pos)
            eta = self._ensure_frame_loaded(frame_idx)
            if eta is None:
                self._request_frame_load(pos, frame_idx)
                self._show_chart_message(self._missing_frame_message(frame_idx))
                self._sync_table_current_frame()
                self._recompute_live_stats()
                return
            from openfcd.core.profile import (
                build_profile_composite_context,
                render_profile_composite_context,
                resolve_body_polygon,
            )

            frame_name = self._frame_names.get(frame_idx) if frame_idx is not None else None
            body_polygon, body_source = resolve_body_polygon(self._annotation, frame_name)
            context = build_profile_composite_context(
                eta=eta,
                profile_line=self._get_line_for_pos(pos),
                viz_params=self._profile_viz_params(),
                frame_idx=frame_idx,
                frame_name=frame_name,
                run_id=getattr(self._spec, "run_id", None),
                body_polygon_rc=body_polygon,
                body_source=body_source,
                spatial_calibration=self._frame_calibrations.get(frame_idx),
            )
            render_profile_composite_context(
                context,
                fig=self._fig,
                frame_label=f"Profile Composite - frame {frame_idx}"
                if frame_idx is not None
                else None,
            )
            # Reset overlay refs (matplotlib clears axes on render).
            self._lower_ax = self._detect_lower_axis()
            self._hover_vline = None
            self._hover_text = None
            self._segment_patches = []
            self._peak_artists = []
            # Slider handlers only move _current_frame_pos, so the table's
            # segment list is brought up to date here.
            self._sync_table_current_frame()
            # Also redraws the segment and peak overlay on the new axes.
            self._recompute_live_stats()
            # Draw synchronously so the Agg buffer matches the canvas size before
            # the next paintEvent.
            self._fig.canvas.draw()
        finally:
            # Leave the rendering state. A request that arrived during the
            # repaint restarts the timer; on the third in a row, render the
            # latest position immediately and return to idle so that it is not
            # lost.
            if self._pending_render_dirty:
                self._render_dirty_rearm_count += 1
                if self._render_dirty_rearm_count >= 3:
                    final_pos = self._pending_idx
                    self._pending_render_dirty = False
                    self._render_state_log.append(
                        (time.monotonic(), "rendering", "rendering", "rearm_cap_final_consume")
                    )
                    # The state stays "rendering" to satisfy the assertion in the
                    # recursive call; it is reset to idle below.
                    try:
                        self.__show_chart(final_pos)
                    except Exception:
                        _logger.exception("rearm cap final consume failed at idx=%s", final_pos)
                    _logger.error(
                        "render rearm cap reached at idx=%s; final frame may lag, "
                        "retrigger via slider/resize",
                        final_pos,
                    )
                    self._render_state = "idle"
                    self._render_dirty_rearm_count = 0
                    self._render_state_log.append(
                        (time.monotonic(), "rendering", "idle", "rearm_cap_finalized")
                    )
                else:
                    self._pending_render_dirty = False
                    self._render_state = "scheduled"
                    self._render_state_log.append(
                        (time.monotonic(), "rendering", "scheduled", "dirty_rearm")
                    )
                    self._render_timer.start()
            else:
                self._render_state = "idle"
                self._render_dirty_rearm_count = 0
                self._render_state_log.append(
                    (time.monotonic(), "rendering", "idle", "render_complete")
                )

    def _detect_lower_axis(self):
        """Return the lowest axis of the figure, taken to be the η(x) profile."""
        if self._fig is None:
            return None
        axes = self._fig.get_axes()
        if not axes:
            return None
        return min(axes, key=lambda a: a.get_position().y0)

    def _missing_frame_message(self, frame_idx: int | None) -> str:
        """Say why the height field of ``frame_idx`` is not shown."""
        if frame_idx is None:
            return "This scene has no frames"
        if self._profile_run_id is None:
            return "No results yet. Run a computation first."
        if frame_idx in self._frame_errors:
            return f"Could not read frame {frame_idx}: {self._frame_errors[frame_idx][:160]}"
        if self._can_load_frame(frame_idx):
            return f"Loading frame {frame_idx}…"
        return f"This run has no height field for frame {frame_idx}"

    def _show_chart_message(self, message: str) -> None:
        self._fig.clear()
        ax = self._fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=tokens.TEXT_SECONDARY,
            fontsize=11,
            wrap=True,
        )
        self._lower_ax = None
        self._hover_vline = None
        self._hover_text = None
        self._segment_patches = []
        self._peak_artists = []
        self._fig.canvas.draw()

    # Edit Lines flow

    def _enter_annotation(self) -> None:
        # The chart is hidden on the annotator page, so drop any pending repaint.
        self._render_timer.stop()
        prev_state = self._render_state
        self._render_state = "idle"
        self._pending_render_dirty = False
        self._render_dirty_rearm_count = 0
        self._render_state_log.append((time.monotonic(), prev_state, "idle", "enter_annotation"))
        self._annotating_per_frame = True
        self._mode_stack.setCurrentIndex(1)
        self._btn_edit.setVisible(False)
        self._btn_done.setVisible(True)
        self._show_annotator_frame(self._current_frame_pos)

    def _show_annotator_frame(self, pos: int) -> None:
        frame_idx = self._frame_idx_at(pos)
        eta = self._ensure_frame_loaded(frame_idx)
        if eta is None:
            self._request_frame_load(pos, frame_idx)
        self._annotator.set_image(eta, self._missing_frame_message(frame_idx))
        if self._annotating_per_frame:
            line = self._get_line_for_pos(pos)
            self._annotator.set_committed_line(line)
        else:
            ann_line = None
            if self._annotation is not None and self._annotation.profile_line is not None:
                pl = self._annotation.profile_line
                ann_line = (pl.start, pl.end)
            self._annotator.set_committed_line(ann_line)

    def _finish_annotation(self) -> None:
        """Save the drawn line, then go to the next frame without one or the chart."""
        pos = self._current_frame_pos
        frame_idx = self._frame_idx_at(pos)
        saved = False
        if frame_idx is not None and self._spec is not None:
            line = self._annotator.current_line_rowcol()
            if line is not None:
                from openfcd.io.scene import ProfileLine

                if self._spec.profile_lines is None:
                    self._spec = self._spec.model_copy(update={"profile_lines": {}})
                updated_lines = dict(self._spec.profile_lines or {})
                updated_lines[frame_idx] = ProfileLine(p0=line[0], p1=line[1])
                self._spec = self._spec.model_copy(update={"profile_lines": updated_lines})
                self.scene_changed.emit(self._spec)
                # Also store it in annotation.profile_line for wave statistics.
                from openfcd.io.annotation import ProfileLineData

                new_pl = ProfileLineData(start=line[0], end=line[1])
                # Commit to the session so the line survives scene re-entry.
                self._commit_profile_line(new_pl)
                saved = True
        if not saved:
            self._enter_annotation()
            return
        next_missing = self._first_missing_line_pos(pos + 1)
        if next_missing is not None:
            self._set_frame_pos(next_missing)
            self._enter_annotation()
            return
        self._annotating_per_frame = False
        self._mode_stack.setCurrentIndex(0)
        self._btn_done.setVisible(False)
        self._btn_edit.setVisible(True)
        self._request_render(self._current_frame_pos)

    def apply_viz(self, params: dict) -> None:
        """Replace the scene's visualization parameters and return to the chart."""
        if self._spec is not None:
            self._spec = self._spec.model_copy(update={"viz_params": dict(params)})
        self._annotating_per_frame = False
        self._mode_stack.setCurrentIndex(0)
        self._btn_done.setVisible(False)
        self._btn_edit.setVisible(True)
        self._request_render(self._current_frame_pos)

    def current_slider_value(self) -> int:
        return int(self._current_frame_pos)

    def set_preferred_frame_pos(self, pos: int | None) -> None:
        self._preferred_frame_pos = pos

    # Segment-collect interaction

    def _on_collect_toggled(self, checked: bool) -> None:
        self._pending_first_x = None
        if checked:
            self._show_status("Click the start of the segment on the profile")
        else:
            self._status_lbl.setVisible(False)

    def _leave_collect_mode(self) -> None:
        """Both ends of a segment belong to one frame, so changing frame cancels it."""
        self._btn_collect.setChecked(False)
        self._status_lbl.setVisible(False)

    def _show_status(self, text: str) -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setVisible(True)

    def _on_mpl_motion(self, event) -> None:
        """Show a cursor line and the cursor position (mm) on the profile axis."""
        if self._fig is None:
            return
        if self._lower_ax is None or event.inaxes is not self._lower_ax:
            if self._hover_vline is not None:
                try:
                    self._hover_vline.set_visible(False)
                except Exception:
                    pass
            if self._hover_text is not None:
                try:
                    self._hover_text.set_visible(False)
                except Exception:
                    pass
            self._fig.canvas.draw_idle()
            return
        if event.xdata is None or event.ydata is None:
            return
        if self._hover_vline is None:
            try:
                self._hover_vline = self._lower_ax.axvline(
                    event.xdata, color="0.4", linestyle="--", linewidth=0.8, zorder=10
                )
            except Exception:
                self._hover_vline = None
        else:
            try:
                self._hover_vline.set_xdata([event.xdata, event.xdata])
                self._hover_vline.set_visible(True)
            except Exception:
                pass
        label = f"x={event.xdata:.2f} mm  η={event.ydata:.3f} mm"
        if self._hover_text is None:
            try:
                self._hover_text = self._lower_ax.text(
                    0.02,
                    0.95,
                    label,
                    transform=self._lower_ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="0.2",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.85),
                    zorder=11,
                )
            except Exception:
                self._hover_text = None
        else:
            try:
                self._hover_text.set_text(label)
                self._hover_text.set_visible(True)
            except Exception:
                pass
        self._fig.canvas.draw_idle()

    def _on_mpl_click(self, event) -> None:
        """Create a segment from two clicks on the profile axis."""
        if not self._btn_collect.isChecked():
            return
        if self._lower_ax is None or event.inaxes is not self._lower_ax:
            return
        if event.button != 1 or event.xdata is None:
            return
        if self._pending_first_x is None:
            self._pending_first_x = float(event.xdata)
            self._show_status(f"Start at x = {self._pending_first_x:.2f} mm. Click the end.")
            return
        x2 = float(event.xdata)
        x1 = float(self._pending_first_x)
        self._btn_collect.setChecked(False)
        s_lo, s_hi = (x1, x2) if x1 < x2 else (x2, x1)
        if s_hi - s_lo < 1e-3:
            self._show_status("The two points coincide. No segment was added.")
            return
        from openfcd.io.annotation import WaveSegment

        self._append_segment_local(WaveSegment(s_lo_mm=s_lo, s_hi_mm=s_hi))
        self._show_status(f"Added segment {s_lo:.2f} to {s_hi:.2f} mm")

    def _current_frame_key(self) -> str | None:
        """Return ``str(frame_idx)`` for the slider position, or None."""
        frame_idx = self._frame_idx_at(self._current_frame_pos)
        if frame_idx is None:
            return None
        return str(frame_idx)

    def _sync_table_current_frame(self) -> None:
        """Show the current frame's segments in the table."""
        frame_idx = self._frame_idx_at(self._current_frame_pos)
        self._table_panel.set_current_frame(frame_idx)
        self._table_panel.set_previous_frame_has_segments(self._previous_frame_has_segments())

    def _previous_frame_has_segments(self) -> bool:
        if self._spec is None or self._annotation is None:
            return False
        ws = self._annotation.wave_stats
        if ws is None:
            return False
        pos = self._current_frame_pos
        if pos <= 0:
            return False
        prev_idx = self._frame_idx_at(pos - 1)
        if prev_idx is None:
            return False
        return bool(ws.segments_for_frame(prev_idx))

    def _commit_wave_stats(self, new_cfg) -> None:
        """Store a new wave-statistics configuration in the annotation.

        With a session controller the shared annotation is updated and
        re-bound; without one only the scene's local copy changes.
        """
        if self._session is not None:
            self._session.update_wave_stats_config(new_cfg)
            self._annotation = self._session.annotation
        elif self._annotation is not None:
            self._annotation = self._annotation.model_copy(update={"wave_stats": new_cfg})

    def _commit_profile_line(self, new_pl) -> None:
        """Store a new profile line, as ``_commit_wave_stats`` does for statistics."""
        if self._session is not None:
            self._session.set_profile_line(new_pl)
            self._annotation = self._session.annotation
        elif self._annotation is not None:
            self._annotation = self._annotation.model_copy(update={"profile_line": new_pl})

    def _append_segment_local(self, new_seg) -> None:
        """Append ``new_seg`` to the current frame's segments and refresh."""
        if self._annotation is None:
            return
        frame_key = self._current_frame_key()
        if frame_key is None:
            return
        from openfcd.io.annotation import WaveStatsConfig

        old_cfg = self._annotation.wave_stats
        existing = list(old_cfg.segments_for_frame(frame_key)) if old_cfg else []
        # A segment with the default colour gets the first unused cycle colour;
        # indexing by count would collide with survivors after a deletion.
        if new_seg.color == "#1f77b4":
            used = {s.color for s in existing}
            chosen = next(
                (c for c in _COLOR_CYCLE if c not in used),
                _COLOR_CYCLE[len(existing) % len(_COLOR_CYCLE)],
            )
            new_seg = new_seg.model_copy(update={"color": chosen})
        if old_cfg is None:
            new_cfg = WaveStatsConfig(segments_by_frame={frame_key: [new_seg]})
        else:
            new_by_frame = dict(old_cfg.segments_by_frame)
            new_by_frame[frame_key] = existing + [new_seg]
            new_cfg = old_cfg.model_copy(update={"segments_by_frame": new_by_frame})
        self._commit_wave_stats(new_cfg)
        self._table_panel.set_annotation(self._annotation)
        self._sync_table_current_frame()
        self._recompute_live_stats()

    def _on_copy_previous_frame_segments(self) -> None:
        """Copy the previous frame's segments to the current frame."""
        if self._annotation is None or self._annotation.wave_stats is None:
            return
        if self._spec is None:
            return
        pos = self._current_frame_pos
        if pos <= 0:
            return
        prev_idx = self._frame_idx_at(pos - 1)
        cur_idx = self._frame_idx_at(pos)
        if prev_idx is None or cur_idx is None:
            return
        old_cfg = self._annotation.wave_stats
        prev_segs = old_cfg.segments_for_frame(prev_idx)
        if not prev_segs:
            return
        # Copy the segments so the frames do not share objects.
        new_segs = [seg.model_copy() for seg in prev_segs]
        new_by_frame = dict(old_cfg.segments_by_frame)
        new_by_frame[str(cur_idx)] = new_segs
        new_cfg = old_cfg.model_copy(update={"segments_by_frame": new_by_frame})
        self._commit_wave_stats(new_cfg)
        self._table_panel.set_annotation(self._annotation)
        self._sync_table_current_frame()
        self._recompute_live_stats()

    # Live wave-stats computation

    def _recompute_live_stats(self) -> None:
        """Recompute wave statistics and refresh the table and profile overlay.

        Call after any change to the segments, their visibility or the frame.
        """
        from openfcd.core.profile_live_stats import (
            compute_live_stats,
            resolve_px_per_mm,
        )

        ann = self._annotation
        frame_idx = self._frame_idx_at(self._current_frame_pos)
        eta = self._ensure_frame_loaded(frame_idx)
        # The frame's own line, else the annotation-wide line.
        pl_endpoints = self._get_line_for_pos(self._current_frame_pos)
        if pl_endpoints is None and ann is not None and ann.profile_line is not None:
            pl_endpoints = (tuple(ann.profile_line.start), tuple(ann.profile_line.end))

        segments: list[tuple[float, float]] = []
        prominence_k = 0.0
        if ann is not None and ann.wave_stats is not None and frame_idx is not None:
            segments = [
                (float(s.s_lo_mm), float(s.s_hi_mm))
                for s in ann.wave_stats.segments_for_frame(frame_idx)
            ]
            prominence_k = float(ann.wave_stats.peak_prominence_k)

        cal = self._frame_calibrations.get(frame_idx) if frame_idx is not None else None
        viz_params = self._spec.viz_params if self._spec is not None else None
        stats = compute_live_stats(
            eta=eta,
            profile_line=pl_endpoints,
            segments=segments,
            prominence_k=prominence_k,
            px_per_mm=resolve_px_per_mm(cal, viz_params) or 1.0,
        )
        self._live_frame_stats = stats
        self._table_panel.set_live_stats(stats)
        self._overlay_segments(self._active_segment_idx)
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    # Segment overlay on 1D subplot

    def _overlay_segments(self, active_idx: int | None) -> None:
        """Redraw segment spans, peaks and troughs on the profile axis.

        The span of segment ``active_idx`` is emphasised; ``None`` emphasises
        none.
        """
        for patch in self._segment_patches:
            try:
                patch.remove()
            except Exception:
                pass
        self._segment_patches = []
        for art in self._peak_artists:
            try:
                art.remove()
            except Exception:
                pass
        self._peak_artists = []

        # The axis is switched off when it holds a message instead of a profile.
        if self._lower_ax is None or not self._lower_ax.axison:
            return
        if self._annotation is None or self._annotation.wave_stats is None:
            return
        frame_idx = self._frame_idx_at(self._current_frame_pos)
        if frame_idx is None:
            return
        segs = self._annotation.wave_stats.segments_for_frame(frame_idx)
        if not segs:
            return

        y0, y1 = self._lower_ax.get_ylim()
        for idx, seg in enumerate(segs):
            if not seg.visible:
                continue
            alpha = 0.35 if idx == active_idx else 0.15
            try:
                patch = self._lower_ax.axvspan(
                    seg.s_lo_mm,
                    seg.s_hi_mm,
                    facecolor=seg.color,
                    alpha=alpha,
                    edgecolor=seg.color if idx == active_idx else "none",
                    linewidth=1.2 if idx == active_idx else 0.0,
                    zorder=5,
                )
                self._segment_patches.append(patch)
            except Exception:
                pass

        # Peaks (circles) and troughs (triangles) from the live statistics.
        stats = self._live_frame_stats
        if stats is not None:
            for seg_stats in stats.segments:
                idx = int(seg_stats.segment_idx)
                if idx >= len(segs) or not segs[idx].visible:
                    continue
                color = segs[idx].color
                try:
                    if seg_stats.peaks_s_mm.size:
                        a = self._lower_ax.scatter(
                            seg_stats.peaks_s_mm,
                            seg_stats.peaks_eta,
                            s=36,
                            marker="o",
                            facecolors=color,
                            edgecolors="black",
                            linewidths=0.6,
                            alpha=0.85,
                            zorder=8,
                        )
                        self._peak_artists.append(a)
                    if seg_stats.troughs_s_mm.size:
                        b = self._lower_ax.scatter(
                            seg_stats.troughs_s_mm,
                            seg_stats.troughs_eta,
                            s=36,
                            marker="v",
                            facecolors=color,
                            edgecolors="black",
                            linewidths=0.6,
                            alpha=0.85,
                            zorder=8,
                        )
                        self._peak_artists.append(b)
                except Exception:
                    pass

        # Restore y-limits in case axvspan changed them
        try:
            self._lower_ax.set_ylim(y0, y1)
        except Exception:
            pass

    # Table-event handlers

    def _on_table_row_clicked(self, idx: int) -> None:
        self._active_segment_idx = idx
        self._overlay_segments(idx)
        if self._fig is not None:
            self._fig.canvas.draw_idle()

    def _on_table_segment_edited(self, idx: int, new_seg) -> None:
        if self._annotation is None or self._annotation.wave_stats is None:
            return
        frame_key = self._current_frame_key()
        if frame_key is None:
            return
        old_cfg = self._annotation.wave_stats
        cur_segs = list(old_cfg.segments_for_frame(frame_key))
        if idx >= len(cur_segs):
            return
        cur_segs[idx] = new_seg
        new_by_frame = dict(old_cfg.segments_by_frame)
        new_by_frame[frame_key] = cur_segs
        new_cfg = old_cfg.model_copy(update={"segments_by_frame": new_by_frame})
        self._commit_wave_stats(new_cfg)
        self._table_panel.set_annotation(self._annotation)
        self._sync_table_current_frame()
        self._recompute_live_stats()

    def _on_table_segment_deleted(self, idx: int) -> None:
        if self._annotation is None or self._annotation.wave_stats is None:
            return
        frame_key = self._current_frame_key()
        if frame_key is None:
            return
        old_cfg = self._annotation.wave_stats
        cur_segs = list(old_cfg.segments_for_frame(frame_key))
        if idx >= len(cur_segs):
            return
        cur_segs.pop(idx)
        new_by_frame = dict(old_cfg.segments_by_frame)
        new_by_frame[frame_key] = cur_segs
        new_cfg = old_cfg.model_copy(update={"segments_by_frame": new_by_frame})
        self._commit_wave_stats(new_cfg)
        if self._active_segment_idx is not None and self._active_segment_idx >= len(cur_segs):
            self._active_segment_idx = None
        self._table_panel.set_annotation(self._annotation)
        self._sync_table_current_frame()
        self._recompute_live_stats()

    def _on_table_visibility_toggled(self, idx: int, visible: bool) -> None:
        # The table also emits segmentEdited, which stores the change; this only
        # refreshes the overlay.
        self._recompute_live_stats()

    def export_context(self) -> dict:
        """Return the current frame's live state for the figure export, ready for JSON."""
        frame_idx = self._frame_idx_at(self._current_frame_pos)
        # Never load a missing frame here: the export subprocess reads frame
        # metadata and calibration from results.h5. Only live annotation state
        # and already cached metadata are passed on.
        frame_name = self._frame_names.get(frame_idx) if frame_idx is not None else None
        from openfcd.core.profile import resolve_body_polygon

        body_polygon, body_source = resolve_body_polygon(self._annotation, frame_name)
        calibration = self._frame_calibrations.get(frame_idx)
        return {
            "frame_idx": frame_idx,
            "frame_name": frame_name,
            "spatial_calibration": None
            if calibration is None
            else {
                "pixel_per_mm": float(calibration.pixel_per_mm),
                "spatial_calibration_source": calibration.source,
            },
            "profile_line": self._get_line_for_pos(self._current_frame_pos),
            "run_id": getattr(self._spec, "run_id", None),
            "body_polygon_rc": body_polygon,
            "body_source": body_source,
            "layout_mode": "export",
        }

    def closeEvent(self, event) -> None:
        self._retire_frame_worker()
        super().closeEvent(event)
