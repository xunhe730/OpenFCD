"""Background measurement of the image scale."""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal, pyqtSlot

_log = logging.getLogger(__name__)


class _Signals(QObject):
    measured = pyqtSignal(object, object)  # key, scale in px/mm or None


class _MeasureTask(QRunnable):
    def __init__(self, key: tuple, project, project_dir: Path, signals: _Signals) -> None:
        super().__init__()
        self._key = key
        self._project = project
        self._project_dir = project_dir
        self._signals = signals

    def run(self) -> None:
        from openfcd.pipeline.scale import project_scale

        try:
            scale = project_scale(self._project, self._project_dir)
        except Exception:
            _log.exception("Failed to measure the image scale")
            scale = None
        self._signals.measured.emit(self._key, scale)


class ImageScale(QObject):
    """Provide the image scale of a session without blocking the GUI thread.

    The scale is measured again when the reference image or the checker cell size
    changes.
    """

    measured = pyqtSignal()  # a new scale is available

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._key: tuple | None = None
        self._scale: float | None = None
        self._pending_key: tuple | None = None
        # Tasks also hold this object, so it outlives them if the window closes.
        self._signals = _Signals()
        self._signals.measured.connect(self._on_measured)

    def is_known(self, session) -> bool:
        """Return whether the scale is measured; start the measurement if it is not."""
        key = (session.reference_key(), session.project.geometry.pattern_period_mm)
        if key == self._key:
            return True
        if key != self._pending_key:
            self._pending_key = key
            project = session.project.model_copy(deep=True)
            QThreadPool.globalInstance().start(
                _MeasureTask(key, project, session.project_path, self._signals)
            )
        return False

    def px_per_mm(self, session) -> float | None:
        """Return the scale, or None while unknown or if no checkerboard is visible."""
        return self._scale if self.is_known(session) else None

    @pyqtSlot(object, object)
    def _on_measured(self, key: tuple, scale: float | None) -> None:
        if key != self._pending_key:
            return
        self._pending_key = None
        self._key, self._scale = key, scale
        self.measured.emit()
