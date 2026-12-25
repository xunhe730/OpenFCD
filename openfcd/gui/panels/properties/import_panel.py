"""Image source panel for the Images node of the tree."""

from __future__ import annotations

from PyQt6.QtWidgets import QVBoxLayout, QWidget

from openfcd.gui.widgets.prop_widgets import PropGroup, PropInput


class ImportPanel(QWidget):
    """Show the image folder, filename pattern and frame count."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        g = PropGroup("Image Source")
        self._folder = PropInput("", mono=True)
        self._folder.setReadOnly(True)
        g.add_row("Folder", self._folder)
        self._pattern = PropInput("Img*.jpg", mono=True)
        self._pattern.setReadOnly(True)
        g.add_row("Pattern", self._pattern)
        self._count = PropInput("0", mono=True)
        self._count.setReadOnly(True)
        g.add_row("Frame count", self._count)
        layout.addWidget(g)
        layout.addStretch()

    def set_info(self, folder: str, pattern: str, count: int) -> None:
        self._folder.setText(folder)
        self._pattern.setText(pattern)
        self._count.setText(str(count))
