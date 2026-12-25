"""Status bar with status items and a progress bar."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QWidget

from openfcd.gui import tokens


class StatusBar(QWidget):
    """Bottom bar with monospaced status items and an optional progress bar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedHeight(30)
        self._items: list[str] = []
        self._labels: list[QLabel] = []
        self._setup_ui()
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            f"StatusBar {{ background: {tokens.BG_DOCK}; border-top: 1px solid {tokens.BORDER_SUBTLE}; }}"
        )
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                background: {tokens.BG_TERTIARY};
                border: none;
                border-radius: 4px;
                color: {tokens.TEXT_PRIMARY};
                font-size: 10.5px;
                text-align: center;
            }}
            QProgressBar::chunk {{
                background: {tokens.ACCENT_CLAY};
                border-radius: 4px;
            }}
        """)
        # Rebuild the item labels so they pick up the new colours.
        if self._items:
            self.set_items(self._items)

    def _setup_ui(self) -> None:
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(10, 0, 10, 0)
        self._layout.setSpacing(0)

        self._left_container = QHBoxLayout()
        self._left_container.setSpacing(0)
        self._layout.addLayout(self._left_container)

        self._layout.addStretch()

        self._progress = QProgressBar()
        self._progress.setFixedWidth(240)
        self._progress.setFixedHeight(16)
        self._progress.setTextVisible(True)
        self._progress.setFormat("%p%")
        self._progress.setVisible(False)
        self._layout.addWidget(self._progress)

    def set_items(self, items: list[str]) -> None:
        """Replace all status items; empty ones are left out."""
        items = [text for text in items if text]
        self._items = items
        for lbl in self._labels:
            self._left_container.removeWidget(lbl)
            lbl.hide()  # stays visible until deletion, for example behind a dialog
            lbl.deleteLater()
        self._labels.clear()

        for i, text in enumerate(items):
            lbl = QLabel(text)
            lbl.setStyleSheet(
                f"color: {tokens.TEXT_SECONDARY}; font-size: 11px; "
                f"font-family: {tokens.FONT_MONO}; padding: 0 10px;"
            )
            self._left_container.addWidget(lbl)
            self._labels.append(lbl)
            if i < len(items) - 1:
                sep = QLabel("│")
                sep.setStyleSheet(f"color: {tokens.BORDER_STRONG}; font-size: 11px;")
                self._left_container.addWidget(sep)
                self._labels.append(sep)

    def show_progress(self, value: int = 0, maximum: int = 100) -> None:
        """Show a determinate progress bar."""
        self._progress.setMaximum(maximum)
        self._progress.setValue(value)
        self._progress.setVisible(True)

    def show_busy(self) -> None:
        """Show an indeterminate progress bar for work of unknown duration."""
        self._progress.setMaximum(0)
        self._progress.setValue(0)
        self._progress.setVisible(True)

    def set_progress(self, value: int) -> None:
        self._progress.setValue(value)

    def hide_progress(self) -> None:
        """Hide the progress bar and reset its range."""
        self._progress.setVisible(False)
        self._progress.setMaximum(100)
        self._progress.setValue(0)
