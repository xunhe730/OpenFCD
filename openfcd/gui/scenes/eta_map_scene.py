"""Scene view that steps through η heatmaps of selected frames in ``results.h5``."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from openfcd.gui import tokens
from openfcd.gui.controllers.run_result_loader import latest_run_with_results
from openfcd.gui.scenes.eta_map import EtaMap
from openfcd.gui.scenes.viz_defaults import map_limits


class _EtaFrameWorker(QThread):
    """Read one eta frame off the GUI thread."""

    result_ready = pyqtSignal(object)  # dict: request ids, frame indices, eta, error

    def __init__(
        self,
        project_path: Path,
        run_id: str,
        slider_idx: int,
        frame_idx: int,
        generation: int,
        request_id: int,
    ) -> None:
        super().__init__()
        self._project_path = project_path
        self._run_id = run_id
        self._slider_idx = int(slider_idx)
        self._frame_idx = int(frame_idx)
        self._generation = int(generation)
        self._request_id = int(request_id)

    def run(self) -> None:
        eta = None
        error = None
        try:
            if self.isInterruptionRequested():
                return
            from openfcd.io.result import HDF5ResultStore

            store = HDF5ResultStore.open(
                self._project_path / "runs" / self._run_id / "results.h5", "r"
            )
            try:
                arr = store.read_frame("default", self._frame_idx)
                if arr.ndim == 2 and arr.size > 1:
                    eta = np.asarray(arr, dtype=np.float64)
            finally:
                store.close()
        except Exception as exc:
            error = str(exc)
        if self.isInterruptionRequested():
            return
        self.result_ready.emit(
            {
                "generation": self._generation,
                "request_id": self._request_id,
                "slider_idx": self._slider_idx,
                "frame_idx": self._frame_idx,
                "eta": eta,
                "error": error,
            }
        )


class EtaMapSceneView(QWidget):
    """Show one scene's η frames with a slider over its ``frame_indices``."""

    _CACHE_LIMIT = 4

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._spec = None
        self._frame_indices: list[int] = []
        self._project_path: Path | None = None
        self._run_id: str | None = None
        self._available_frames: set[int] = set()
        self._eta_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._worker: _EtaFrameWorker | None = None
        self._pending_disposal: list[_EtaFrameWorker] = []
        self._loading_frame_idx: int | None = None
        self._queued_eta_request: tuple[int, int, int, int] | None = None
        self._generation = 0
        self._request_id = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._title = QLabel("η Map")
        self._title.setContentsMargins(12, 6, 12, 6)
        layout.addWidget(self._title)

        self._eta_map = EtaMap(self)
        layout.addWidget(self._eta_map, 1)

        slider_row = QWidget()
        sr = QHBoxLayout(slider_row)
        sr.setContentsMargins(12, 4, 12, 4)
        self._slider_lbl = QLabel("frame 0/0")
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        # Debounce the slider to prevent re-entrant matplotlib draw() calls.
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(80)
        self._pending_idx = 0
        self._render_timer.timeout.connect(self._do_render)
        self._slider.valueChanged.connect(self._on_slider_moved)
        sr.addWidget(self._slider_lbl)
        sr.addWidget(self._slider, 1)
        layout.addWidget(slider_row)
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self._title.setStyleSheet(f"color:{tokens.TEXT_SECONDARY};font-size:12px;font-weight:600;")
        self._slider_lbl.setStyleSheet(f"color:{tokens.TEXT_MUTED};font-size:11px;")

    def load(self, spec, project_path: Path, slider_pos: int | None = None) -> None:
        """Bind the scene spec and show the frame at ``slider_pos``, by default the first.

        Frames are read on demand from the spec's run, or the latest
        run with results, and kept in a small LRU cache.
        """
        self._generation += 1
        self._retire_current_worker()
        self._spec = spec
        self._frame_indices = list(spec.frame_indices)
        self._project_path = project_path
        self._run_id = None
        self._available_frames = set()
        self._eta_cache.clear()
        self._loading_frame_idx = None
        self._queued_eta_request = None
        title = (spec.viz_params or {}).get("title") or spec.name or "η Map"
        self._title.setText(str(title))

        run_id = spec.run_id or latest_run_with_results(project_path)
        if run_id is None or not self._frame_indices:
            self._eta_map.clear("No run selected")
            self._slider_lbl.setText("frame 0/0")
            self._slider.setMaximum(0)
            return

        h5_path = project_path / "runs" / run_id / "results.h5"
        if not h5_path.exists():
            self._eta_map.clear("Results file not found")
            self._slider_lbl.setText("frame 0/0")
            self._slider.setMaximum(0)
            return
        self._run_id = run_id

        from openfcd.io.result import HDF5ResultStore

        store = None
        try:
            store = HDF5ResultStore.open(h5_path, "r")
            self._available_frames = set(store.list_frames("default"))
        except Exception:
            self._available_frames = set()
        finally:
            if store is not None:
                store.close()

        n = len(self._frame_indices)
        self._slider.setMaximum(n - 1)
        self._slider.setValue(slider_pos or 0)
        self._slider.setVisible(n > 1)
        self._show_frame(self._slider.value())

    def _on_slider_moved(self, idx: int) -> None:
        self._pending_idx = idx
        self._render_timer.start()

    def _do_render(self) -> None:
        self._show_frame(self._pending_idx)

    def _show_frame(self, idx: int) -> None:
        n = len(self._frame_indices)
        frame_idx = self._frame_index_at_slider(idx)
        requested = self._requested_frame_index_at_slider(idx)
        self._slider_lbl.setText(self._slider_label(idx, n, requested, frame_idx is not None))
        if frame_idx is None:
            self._eta_map.clear("No data")
            return
        if frame_idx in self._eta_cache:
            eta = self._eta_cache.pop(frame_idx)
            self._eta_cache[frame_idx] = eta
            self._render_eta(eta)
            return
        self._eta_map.clear(f"Loading frame {frame_idx}…")
        self._request_eta_frame(idx, frame_idx)

    def _frame_index_at_slider(self, slider_idx: int) -> int | None:
        if (
            self._project_path is None
            or self._run_id is None
            or slider_idx < 0
            or slider_idx >= len(self._frame_indices)
        ):
            return None
        frame_idx = int(self._frame_indices[slider_idx])
        if frame_idx not in self._available_frames:
            return None
        return frame_idx

    def _requested_frame_index_at_slider(self, slider_idx: int) -> int | None:
        if slider_idx < 0 or slider_idx >= len(self._frame_indices):
            return None
        return int(self._frame_indices[slider_idx])

    @staticmethod
    def _slider_label(
        slider_idx: int,
        total: int,
        frame_idx: int | None,
        available: bool,
    ) -> str:
        if total <= 0 or frame_idx is None:
            return "frame 0/0"
        label = f"frame {slider_idx + 1}/{total} · result #{frame_idx}"
        if not available:
            label += " missing"
        return label

    def _request_eta_frame(self, slider_idx: int, frame_idx: int) -> None:
        if (
            self._project_path is None
            or self._run_id is None
            or self._loading_frame_idx == frame_idx
        ):
            return
        self._request_id += 1
        if self._worker is not None and self._worker.isRunning():
            self._queued_eta_request = (
                self._generation,
                self._request_id,
                int(slider_idx),
                int(frame_idx),
            )
            self._loading_frame_idx = int(frame_idx)
            return
        self._start_eta_worker(
            self._generation,
            self._request_id,
            int(slider_idx),
            int(frame_idx),
        )

    def _start_eta_worker(
        self,
        generation: int,
        request_id: int,
        slider_idx: int,
        frame_idx: int,
    ) -> None:
        self._loading_frame_idx = frame_idx
        worker = _EtaFrameWorker(
            self._project_path,
            self._run_id,
            slider_idx,
            frame_idx,
            generation,
            request_id,
        )
        self._worker = worker
        worker.result_ready.connect(self._on_eta_loaded)
        worker.finished.connect(lambda worker=worker: self._on_worker_finished(worker))
        worker.start()

    def _start_queued_eta_request(self) -> None:
        if self._worker is not None or self._queued_eta_request is None:
            return
        generation, request_id, slider_idx, frame_idx = self._queued_eta_request
        self._queued_eta_request = None
        if generation != self._generation:
            return
        if (
            self._project_path is None
            or self._run_id is None
            or frame_idx not in self._available_frames
        ):
            return
        if frame_idx in self._eta_cache:
            eta = self._eta_cache.pop(frame_idx)
            self._eta_cache[frame_idx] = eta
            if slider_idx == self._slider.value():
                self._loading_frame_idx = None
                self._render_eta(eta)
            return
        self._start_eta_worker(generation, request_id, slider_idx, frame_idx)

    def _on_eta_loaded(self, payload: dict) -> None:
        if int(payload.get("generation", -1)) != self._generation:
            return
        frame_idx = int(payload.get("frame_idx", -1))
        eta = payload.get("eta")
        if eta is not None:
            self._eta_cache[frame_idx] = eta
            while len(self._eta_cache) > self._CACHE_LIMIT:
                self._eta_cache.popitem(last=False)
        if frame_idx == self._loading_frame_idx:
            self._loading_frame_idx = None

        is_current_request = int(payload.get("request_id", -1)) == self._request_id
        is_current_slider = int(payload.get("slider_idx", -1)) == self._slider.value()
        if not is_current_request or not is_current_slider:
            return
        if eta is None:
            error = payload.get("error")
            message = f"Frame {frame_idx} has no height field"
            if error:
                message = f"Could not read frame {frame_idx}: {str(error)[:120]}"
            self._eta_map.clear(message)
            return
        self._render_eta(eta)

    def _render_eta(self, eta: np.ndarray) -> None:
        params = self._spec.viz_params or {}
        vmin, vmax = map_limits(eta, params)
        self._eta_map.set_data(
            eta,
            colormap=params.get("cmap") or "RdBu_r",
            vmin=vmin,
            vmax=vmax,
            colorbar=params.get("colorbar", "right"),
            crop_to_valid=bool(params.get("crop_to_valid", False)),
        )

    def _retire_current_worker(self) -> None:
        self._queued_eta_request = None
        if self._worker is None:
            return
        worker = self._worker
        self._worker = None
        worker.requestInterruption()
        self._pending_disposal.append(worker)

    def _on_worker_finished(self, worker: _EtaFrameWorker) -> None:
        if worker is self._worker:
            self._worker = None
        if worker in self._pending_disposal:
            self._pending_disposal.remove(worker)
        worker.deleteLater()
        self._start_queued_eta_request()

    def apply_viz(self, params: dict) -> None:
        if self._spec is not None:
            self._spec = self._spec.model_copy(update={"viz_params": dict(params)})
            self._title.setText(str(params.get("title") or self._spec.name or "η Map"))
        self._show_frame(self._slider.value())

    def current_slider_value(self) -> int:
        return self._slider.value()

    def export_context(self) -> dict:
        """Return what the export needs beyond the stored viz parameters."""
        params = (self._spec.viz_params if self._spec is not None else None) or {}
        return {
            "frame_idx": self._requested_frame_index_at_slider(self._slider.value()),
            "title": self._title.text(),
            "crop_to_valid": bool(params.get("crop_to_valid", False)),
        }

    def closeEvent(self, event) -> None:
        self._retire_current_worker()
        super().closeEvent(event)
