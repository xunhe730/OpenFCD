"""Themed form widgets for the properties panels.

They live outside the properties package so that its sub-panels can import them
without a circular import.
"""

from __future__ import annotations

from PyQt6.QtCore import QSize
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from openfcd.gui import tokens


class PropGroup(QWidget):
    """Titled group of labelled rows with a separator below."""

    def __init__(self, title: str, accent: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._accent = accent
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

        self.header = QLabel(title)
        self.header.setContentsMargins(14, 10, 14, 6)
        self._layout.addWidget(self.header)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(14, 2, 14, 12)
        self.content_layout.setSpacing(4)
        self._layout.addWidget(self.content)

        self.sep = QFrame()
        self.sep.setFixedHeight(1)
        self._layout.addWidget(self.sep)

        self._row_labels: list[QLabel] = []
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def add_row(self, label: str, widget: QWidget) -> None:
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 3, 0, 3)
        row_layout.setSpacing(8)

        lbl = QLabel(label)
        lbl.setFixedWidth(110)
        lbl.setStyleSheet(f"font-size: 11.5px; color: {tokens.TEXT_SECONDARY};")
        self._row_labels.append(lbl)

        row_layout.addWidget(lbl)
        row_layout.addWidget(widget)
        self.content_layout.addWidget(row)

    def _apply_theme(self) -> None:
        c = tokens.ACCENT_CLAY if self._accent else tokens.TEXT_SECONDARY
        self.header.setStyleSheet(
            f"font-size: 11px; font-weight: 600; color: {c}; "
            f"letter-spacing: 0.06em; text-transform: uppercase;"
        )
        self.sep.setStyleSheet(f"background: {tokens.BORDER_SUBTLE}; border: none;")
        for lbl in self._row_labels:
            lbl.setStyleSheet(f"font-size: 11.5px; color: {tokens.TEXT_SECONDARY};")


class PropInput(QLineEdit):
    def __init__(self, text: str = "", mono: bool = False, parent=None) -> None:
        super().__init__(text, parent)
        self._mono = mono
        self.setFixedHeight(24)
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        font = tokens.FONT_MONO if self._mono else "inherit"
        self.setStyleSheet(f"""
            QLineEdit {{
                background: {tokens.BG_TERTIARY};
                border: 1px solid {tokens.BORDER_SUBTLE};
                border-radius: 4px;
                padding: 3px 7px;
                color: {tokens.TEXT_PRIMARY};
                font-family: {font};
                font-size: 11.5px;
            }}
            QLineEdit:focus {{
                border: 1px solid {tokens.ACCENT_CLAY};
            }}
        """)


class PropSelect(QComboBox):
    def __init__(self, items: list[str], parent=None) -> None:
        super().__init__(parent)
        self.addItems(items)
        self.setFixedHeight(24)
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self.setStyleSheet(f"""
            QComboBox {{
                background: {tokens.BG_TERTIARY};
                border: 1px solid {tokens.BORDER_SUBTLE};
                border-radius: 4px;
                padding: 3px 7px;
                color: {tokens.TEXT_PRIMARY};
                font-size: 11.5px;
            }}
            QComboBox::drop-down {{
                border: none;
                width: 20px;
            }}
        """)


def action_button(text: str, primary: bool = False, icon: QIcon | None = None) -> QPushButton:
    """Create a themed action button; ``primary`` uses the accent colour."""
    btn = QPushButton(text)
    if icon is not None:
        btn.setIcon(icon)
        btn.setIconSize(QSize(16, 16))
    btn.setFixedHeight(28)

    def apply():
        if primary:
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: {tokens.ACCENT_CLAY};
                    color: #fff;
                    border: none;
                    border-radius: 5px;
                    padding: 4px 14px;
                    font-size: 12px;
                    font-weight: 600;
                    font-family: {tokens.FONT_UI};
                }}
                QPushButton:hover {{
                    background: {tokens.ACCENT_CLAY_HOVER};
                }}
            """)
        else:
            btn.setStyleSheet(f"""
                QPushButton {{
                    background: {tokens.BG_TERTIARY};
                    color: {tokens.TEXT_PRIMARY};
                    border: 1px solid {tokens.BORDER_SUBTLE};
                    border-radius: 5px;
                    padding: 4px 14px;
                    font-size: 12px;
                    font-family: {tokens.FONT_UI};
                }}
                QPushButton:hover {{
                    background: {tokens.BORDER_SUBTLE};
                }}
            """)

    apply()
    tokens.on_theme_changed(apply)
    return btn


__all__ = [
    "PropGroup",
    "PropInput",
    "PropSelect",
    "action_button",
]
