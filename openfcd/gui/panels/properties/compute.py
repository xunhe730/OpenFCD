"""Panel for the run parameters and the button that processes all frames."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QFrame, QScrollArea, QVBoxLayout, QWidget

from openfcd.gui.icons import ICON_RUN, get_icon
from openfcd.gui.widgets.prop_widgets import (
    PropGroup,
    PropInput,
    PropSelect,
)
from openfcd.gui.widgets.prop_widgets import (
    action_button as _action_button,
)


class ComputePanel(QWidget):
    """Edit the required setup parameters and the adjustable processing defaults."""

    run_all_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        g1 = PropGroup("Required Parameters", accent=True)
        self._period_mm = PropInput("", mono=True)
        self._period_mm.setPlaceholderText("e.g. 1.2")
        self._period_mm.setToolTip("Side length of one checker cell")
        g1.add_row("Checker side (mm)", self._period_mm)
        self._glass_mm = PropInput("3.0", mono=True)
        g1.add_row("Glass (mm)", self._glass_mm)
        self._fluid_mm = PropInput("12.0", mono=True)
        g1.add_row("Fluid depth (mm)", self._fluid_mm)

        self._preset = PropSelect(
            [
                "pattern_below_window",
                "immersed_pattern",
                "custom",
            ]
        )
        g1.add_row("Optical preset", self._preset)
        layout.addWidget(g1)

        g2 = PropGroup("System Defaults (adjustable)")
        self._flatfield = PropInput("300.0", mono=True)
        g2.add_row("Flatfield σ (px)", self._flatfield)
        self._detrend = PropSelect(["plane", "none"])
        g2.add_row("Detrend", self._detrend)
        self._taper_alpha = PropInput("0.08", mono=True)
        g2.add_row("Taper α", self._taper_alpha)
        self._edge_nan = PropInput("3.0", mono=True)
        g2.add_row("Edge NaN (mm)", self._edge_nan)
        self._workers = PropInput("auto", mono=True)
        g2.add_row("Workers", self._workers)
        layout.addWidget(g2)

        g3 = PropGroup("Execute")
        self._btn_run = _action_button("Run All Frames", primary=True, icon=get_icon(ICON_RUN))
        self._btn_run.clicked.connect(self.run_all_clicked)
        g3.content_layout.addWidget(self._btn_run)
        layout.addWidget(g3)

        layout.addStretch()
        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
