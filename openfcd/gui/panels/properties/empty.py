"""Placeholder panel shown when nothing is selected in the tree."""

from __future__ import annotations

from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from openfcd.gui import tokens


class _EmptyPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        lbl = QLabel("Select an item in the tree to view its properties.")
        lbl.setWordWrap(True)
        self._label = lbl
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()
        layout.addWidget(lbl)
        layout.addStretch()

    def _apply_theme(self) -> None:
        self._label.setStyleSheet(f"color: {tokens.TEXT_MUTED}; font-size: 12px;")
