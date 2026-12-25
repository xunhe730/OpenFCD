"""Scene view of the per-pixel RMS height, sqrt(mean(η²)), over selected frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from openfcd.gui import tokens
from openfcd.gui.controllers.run_result_loader import latest_run_with_results
from openfcd.gui.scenes.eta_map import EtaMap
from openfcd.gui.scenes.rms_data import scene_rms
from openfcd.gui.scenes.viz_defaults import map_limits
from openfcd.io.result import HDF5ResultStore


class _RmsWorker(QThread):
    """Compute the RMS map in a background thread."""

    result_ready = pyqtSignal(object)  # np.ndarray or None
    failed = pyqtSignal(str)

    def __init__(self, h5_path: Path, frame_indices: list[int]) -> None:
        super().__init__()
        self._h5_path = h5_path
        self._frame_indices = list(frame_indices)

    def run(self) -> None:
        try:
            with HDF5ResultStore.open(self._h5_path, "r") as store:
                rms = scene_rms(store, "default", self._frame_indices, self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.result_ready.emit(rms)
        except Exception as exc:
            self.failed.emit(str(exc))


class RmsSceneView(QWidget):
    """Show the per-pixel η RMS (mm) over a scene's frames."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._worker: _RmsWorker | None = None
        self._pending_disposal: list[_RmsWorker] = []
        self._generation = 0
        self._cached_rms: np.ndarray | None = None
        self._cache_key: tuple | None = None
        self._frame_indices: list[int] = []
        self._scene_label = "RMS"
        self._viz_params: dict = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._title = QLabel("RMS")
        self._title.setContentsMargins(12, 6, 12, 6)
        layout.addWidget(self._title)
        self._status = QLabel("Computing…")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status, 1)
        self._eta_map = EtaMap(self)
        self._eta_map.setVisible(False)
        layout.addWidget(self._eta_map, 1)
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self._title.setStyleSheet(f"color:{tokens.TEXT_SECONDARY};font-size:12px;font-weight:600;")
        self._status.setStyleSheet(f"color:{tokens.TEXT_MUTED};font-size:12px;padding:20px;")

    def load(self, spec, project_path: Path) -> None:
        self._generation += 1
        generation = self._generation
        self._retire_current_worker()
        self._frame_indices = [int(idx) for idx in spec.frame_indices]
        self._scene_label = f"{spec.name} ({len(self._frame_indices)} frames)"
        self._viz_params = dict(spec.viz_params or {})
        self._update_title()

        run_id = spec.run_id or latest_run_with_results(project_path)
        h5_path = project_path / "runs" / run_id / "results.h5" if run_id else None
        if h5_path is None or not h5_path.exists():
            self._cache_key = None
            self._cached_rms = None
            self._show_message("No data — run a computation first.")
            return
        key = (h5_path, h5_path.stat().st_mtime_ns, tuple(self._frame_indices))
        if self._cache_key == key and self._cached_rms is not None:
            self._show_rms(self._cached_rms)
            return
        self._cache_key = key
        self._cached_rms = None
        self._show_message("Computing RMS…")
        self._worker = _RmsWorker(h5_path, self._frame_indices)
        self._worker.result_ready.connect(lambda rms, gen=generation: self._on_result(gen, rms))
        self._worker.failed.connect(lambda msg, gen=generation: self._on_failed(gen, msg))
        self._worker.finished.connect(lambda worker=self._worker: self._on_worker_finished(worker))
        self._worker.start()

    def _update_title(self) -> None:
        self._title.setText(str(self._viz_params.get("title") or self._scene_label))

    def _show_message(self, text: str) -> None:
        self._status.setText(text)
        self._status.setVisible(True)
        self._eta_map.setVisible(False)

    def _retire_current_worker(self) -> None:
        if self._worker is None:
            return
        worker = self._worker
        self._worker = None
        worker.requestInterruption()
        self._pending_disposal.append(worker)

    def _on_worker_finished(self, worker: _RmsWorker) -> None:
        if worker is self._worker:
            self._worker = None
        if worker in self._pending_disposal:
            self._pending_disposal.remove(worker)
        worker.deleteLater()

    def _on_result(self, generation: int, rms) -> None:
        if generation != self._generation:
            return
        if rms is None:
            self._show_message("None of the selected frames has a height field.")
            return
        self._cached_rms = rms
        self._show_rms(rms)

    def _on_failed(self, generation: int, msg: str) -> None:
        if generation != self._generation:
            return
        self._show_message(f"Could not compute the RMS map: {msg[:120]}")

    def _show_rms(self, rms: np.ndarray) -> None:
        self._status.setVisible(False)
        self._eta_map.setVisible(True)
        vmin, vmax = map_limits(rms, self._viz_params, zero_based=True)
        self._eta_map.set_data(
            rms,
            colormap=self._viz_params.get("cmap") or "magma",
            vmin=vmin,
            vmax=vmax,
            colorbar=self._viz_params.get("colorbar", "right"),
            colorbar_label="η RMS [mm]",
        )

    def apply_viz(self, params: dict) -> None:
        self._viz_params = dict(params)
        self._update_title()
        if self._cached_rms is not None:
            self._show_rms(self._cached_rms)

    def export_context(self) -> dict:
        """Return what the export needs beyond the stored viz parameters."""
        return {"frame_indices": list(self._frame_indices), "title": self._title.text()}

    def closeEvent(self, event) -> None:
        self._retire_current_worker()
        for worker in list(self._pending_disposal):
            worker.requestInterruption()
        super().closeEvent(event)
