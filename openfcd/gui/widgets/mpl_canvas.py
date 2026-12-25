"""Matplotlib canvas that does not dictate the size of its parent window."""

from __future__ import annotations

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from PyQt6.QtCore import QSize


class CompactCanvas(FigureCanvasQTAgg):
    """Canvas with fixed size hints instead of hints derived from figsize × dpi."""

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        return QSize(200, 150)

    def sizeHint(self) -> QSize:  # type: ignore[override]
        return QSize(400, 300)
