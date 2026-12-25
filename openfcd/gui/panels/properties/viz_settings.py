"""Panel with the colormap, range, type-specific and export controls of a scene."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from openfcd.gui import tokens
from openfcd.gui.widgets.prop_widgets import (
    PropGroup,
    PropInput,
    PropSelect,
)
from openfcd.gui.widgets.prop_widgets import (
    action_button as _action_button,
)


class VizSettingsPanel(QWidget):
    """Edit the visualization parameters of a scene."""

    export_png_clicked = pyqtSignal()
    export_pdf_clicked = pyqtSignal()
    apply_clicked = pyqtSignal(dict)  # complete viz_params dict
    reset_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene_type = "eta_map"
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        g = PropGroup("Visualization", accent=True)

        self._cmap = PropSelect(
            ["RdBu_r", "viridis", "plasma", "inferno", "coolwarm", "magma", "seismic"]
        )
        g.add_row("Colormap", self._cmap)

        vmin_row = QWidget()
        vrl = QHBoxLayout(vmin_row)
        vrl.setContentsMargins(0, 0, 0, 0)
        vrl.setSpacing(4)
        self._vmin = PropInput(mono=True)
        self._vmin.setPlaceholderText("auto")
        self._vmin.setFixedWidth(70)
        self._vmin_auto = QCheckBox("auto")
        self._vmin_auto.setChecked(True)
        self._vmin_auto.toggled.connect(lambda c: self._vmin.setEnabled(not c))
        self._vmin.setEnabled(False)
        vrl.addWidget(self._vmin)
        vrl.addWidget(self._vmin_auto)
        vrl.addStretch()
        g.add_row("vmin", vmin_row)

        vmax_row = QWidget()
        vxl = QHBoxLayout(vmax_row)
        vxl.setContentsMargins(0, 0, 0, 0)
        vxl.setSpacing(4)
        self._vmax = PropInput(mono=True)
        self._vmax.setPlaceholderText("auto")
        self._vmax.setFixedWidth(70)
        self._vmax_auto = QCheckBox("auto")
        self._vmax_auto.setChecked(True)
        self._vmax_auto.toggled.connect(lambda c: self._vmax.setEnabled(not c))
        self._vmax.setEnabled(False)
        vxl.addWidget(self._vmax)
        vxl.addWidget(self._vmax_auto)
        vxl.addStretch()
        g.add_row("vmax", vmax_row)

        self._colorbar_pos = PropSelect(["right", "bottom", "none"])
        g.add_row("Colorbar", self._colorbar_pos)

        self._title_edit = PropInput("", mono=False)
        self._title_edit.setPlaceholderText("(auto)")
        g.add_row("Title", self._title_edit)

        self._dpi = PropInput("150", mono=True)
        g.add_row("DPI", self._dpi)

        self._cmap.setToolTip("Colormap of the η or RMS map")
        self._vmin.setToolTip(
            "Lower color limit in mm. Auto: 0 for RMS, otherwise minus the upper limit."
        )
        self._vmax.setToolTip(
            "Upper color limit in mm. Auto: 98th percentile of the absolute values."
        )
        self._colorbar_pos.setToolTip("Colorbar position: right, bottom, or hidden")
        self._title_edit.setToolTip("Optional plot title (leave blank for auto-generated)")
        self._dpi.setToolTip("Output resolution in dots per inch (default 150)")

        layout.addWidget(g)

        self._type_group = PropGroup("Type Parameters")
        self._type_group.setVisible(False)
        self._type_stack = QStackedWidget()

        self._type_stack.addWidget(QWidget())  # index 0: eta_map, no extra controls

        p_prof = QWidget()
        ppl = QVBoxLayout(p_prof)
        ppl.setContentsMargins(0, 0, 0, 0)
        self._line_color = PropInput("red")
        self._profile_color = PropInput("blue")
        self._strip_mm = PropInput("2.0", mono=True)
        self._y_range_mm = PropInput("30.0", mono=True)
        self._min_roi_width_mm = PropInput("160.0", mono=True)
        self._min_roi_height_mm = PropInput("50.0", mono=True)
        self._x_padding_mm = PropInput("5.0", mono=True)
        self._auto_crop = QCheckBox("auto")
        self._auto_crop.setChecked(True)
        self._x_range_mm = PropInput("", mono=True)
        self._x_range_mm.setPlaceholderText("auto or min:max")
        prof_group = PropGroup("Profile Composite")
        prof_group.add_row("Line color", self._line_color)
        prof_group.add_row("Profile color", self._profile_color)
        prof_group.add_row("Strip (mm)", self._strip_mm)
        prof_group.add_row("y range (mm)", self._y_range_mm)
        prof_group.add_row("Min width (mm)", self._min_roi_width_mm)
        prof_group.add_row("Min height (mm)", self._min_roi_height_mm)
        prof_group.add_row("x padding (mm)", self._x_padding_mm)
        prof_group.add_row("Auto crop", self._auto_crop)
        prof_group.add_row("x range (mm)", self._x_range_mm)
        ppl.addWidget(prof_group)
        self._type_stack.addWidget(p_prof)  # index 1: profile

        self._type_stack.addWidget(QWidget())  # index 2: rms, no extra controls

        self._type_group.content_layout.addWidget(self._type_stack)
        layout.addWidget(self._type_group)

        g_act = PropGroup("Apply")
        self._btn_apply = QPushButton("Apply")
        self._btn_apply.setFixedHeight(28)
        self._btn_apply.clicked.connect(self._on_apply)
        g_act.content_layout.addWidget(self._btn_apply)
        self._btn_reset = _action_button("Reset Defaults")
        self._btn_reset.clicked.connect(self.reset_clicked)
        g_act.content_layout.addWidget(self._btn_reset)
        layout.addWidget(g_act)

        g2 = PropGroup("Export")
        self._btn_png = _action_button("Export PNG", primary=True)
        self._btn_png.clicked.connect(self.export_png_clicked)
        g2.content_layout.addWidget(self._btn_png)
        self._btn_pdf = _action_button("Export PDF")
        self._btn_pdf.clicked.connect(self.export_pdf_clicked)
        g2.content_layout.addWidget(self._btn_pdf)
        layout.addWidget(g2)

        layout.addStretch()

        self._dirty = False
        tokens.on_theme_changed(self._style_apply_button)
        self._style_apply_button()
        for widget in [
            self._cmap,
            self._vmin,
            self._vmax,
            self._colorbar_pos,
            self._title_edit,
            self._dpi,
            self._line_color,
            self._profile_color,
            self._strip_mm,
            self._y_range_mm,
            self._min_roi_width_mm,
            self._min_roi_height_mm,
            self._x_padding_mm,
            self._auto_crop,
            self._x_range_mm,
        ]:
            if hasattr(widget, "currentIndexChanged"):
                widget.currentIndexChanged.connect(self._mark_dirty)
            elif hasattr(widget, "textChanged"):
                widget.textChanged.connect(self._mark_dirty)
            elif hasattr(widget, "toggled"):
                widget.toggled.connect(self._mark_dirty)

    def _mark_dirty(self) -> None:
        if not self._dirty:
            self._dirty = True
            self._style_apply_button()

    def _clear_dirty(self) -> None:
        self._dirty = False
        self._style_apply_button()

    def _style_apply_button(self) -> None:
        """Highlight the button while the fields hold changes that are not applied."""
        self._btn_apply.setText("Apply *" if self._dirty else "Apply")
        if self._dirty:
            background, color, border = (
                tokens.ACCENT_CLAY_BG,
                tokens.ACCENT_CLAY,
                tokens.ACCENT_CLAY,
            )
        else:
            background, color, border = (
                tokens.BG_TERTIARY,
                tokens.TEXT_PRIMARY,
                tokens.BORDER_SUBTLE,
            )
        self._btn_apply.setStyleSheet(
            f"background:{background};color:{color};"
            f"border:1px solid {border};border-radius:5px;"
            f"padding:4px 14px;font-size:12px;font-weight:{600 if self._dirty else 400};"
        )

    def _on_apply(self) -> None:
        self._clear_dirty()
        self.apply_clicked.emit(self.get_viz_params())

    @staticmethod
    def _parse_float(text: str, default: float | None = None) -> float | None:
        try:
            return float(text)
        except (TypeError, ValueError):
            return default

    def _current_defaults(self) -> dict:
        from openfcd.gui.scenes.viz_defaults import scene_defaults

        return scene_defaults(self._scene_type)

    def _parse_profile_x_range_value(self) -> tuple[float, float] | None:
        from openfcd.core.profile import parse_profile_x_range

        raw = self._x_range_mm.text().strip()
        parsed = parse_profile_x_range(raw)
        if raw and parsed is None:
            self._x_range_mm.setText("")
            return None
        return parsed

    @staticmethod
    def _positive(value: float | None, default: float) -> float:
        if value is None or value <= 0:
            return default
        return value

    @staticmethod
    def _nonnegative(value: float | None, default: float) -> float:
        if value is None or value < 0:
            return default
        return value

    def get_viz_params(self) -> dict:
        """Return the field values as a ``viz_params`` dict.

        Invalid numbers fall back to the scene defaults, except for ``vmin`` and
        ``vmax``, which are None when automatic and otherwise the raw text. An
        unparsable x range is cleared.
        """
        defaults = self._current_defaults()
        default_dpi = int(defaults.get("dpi", 150))
        params = {
            "cmap": self._cmap.currentText(),
            "vmin": None if self._vmin_auto.isChecked() else self._vmin.text(),
            "vmax": None if self._vmax_auto.isChecked() else self._vmax.text(),
            "colorbar": self._colorbar_pos.currentText(),
            "title": self._title_edit.text() or None,
            "dpi": int(self._dpi.text())
            if self._dpi.text().isdigit() and int(self._dpi.text()) > 0
            else default_dpi,
            "line_color": self._line_color.text() or "red",
            "profile_color": self._profile_color.text() or "blue",
            "strip_mm": self._nonnegative(
                self._parse_float(self._strip_mm.text()),
                float(defaults.get("strip_mm", 0.0)),
            ),
            "y_range_mm": self._positive(
                self._parse_float(self._y_range_mm.text()),
                float(defaults.get("y_range_mm", 30.0)),
            ),
            "min_roi_width_mm": self._positive(
                self._parse_float(self._min_roi_width_mm.text()),
                float(defaults.get("min_roi_width_mm", 160.0)),
            ),
            "min_roi_height_mm": self._positive(
                self._parse_float(self._min_roi_height_mm.text()),
                float(defaults.get("min_roi_height_mm", 50.0)),
            ),
            "x_padding_mm": self._nonnegative(
                self._parse_float(self._x_padding_mm.text()),
                float(defaults.get("x_padding_mm", 0.0)),
            ),
            "auto_crop": self._auto_crop.isChecked(),
        }
        x_range = self._parse_profile_x_range_value()
        params["x_range_mm"] = list(x_range) if x_range is not None else None
        return params

    def set_scene_type(self, scene_type: str) -> None:
        """Show the type-specific controls for *scene_type*."""
        self._scene_type = scene_type
        idx_map = {"eta_map": 0, "profile": 1, "rms": 2}
        self._type_stack.setCurrentIndex(idx_map.get(scene_type, 0))
        self._type_group.setVisible(scene_type == "profile")

    def load_viz_params(self, scene_type_or_params, params: dict | None = None) -> None:
        """Fill the fields from scene defaults overridden by a ``viz_params`` dict.

        Call as ``load_viz_params(params)`` or
        ``load_viz_params(scene_type, params)``.
        """
        if params is None:
            scene_type = self._scene_type
            user_params = dict(scene_type_or_params or {})
        else:
            scene_type = str(scene_type_or_params)
            self.set_scene_type(scene_type)
            user_params = dict(params or {})
        from openfcd.gui.scenes.viz_defaults import scene_defaults

        params = scene_defaults("profile")
        params.update(scene_defaults(scene_type))
        params.update(user_params)
        if "cmap" in params:
            idx = self._cmap.findText(params["cmap"])
            if idx >= 0:
                self._cmap.setCurrentIndex(idx)
        if params.get("vmin") is not None:
            self._vmin_auto.setChecked(False)
            self._vmin.setText(str(params["vmin"]))
        else:
            self._vmin_auto.setChecked(True)
            self._vmin.clear()
        if params.get("vmax") is not None:
            self._vmax_auto.setChecked(False)
            self._vmax.setText(str(params["vmax"]))
        else:
            self._vmax_auto.setChecked(True)
            self._vmax.clear()
        if "dpi" in params:
            self._dpi.setText(str(params["dpi"]))
        if "colorbar" in params:
            idx = self._colorbar_pos.findText(str(params["colorbar"]))
            if idx >= 0:
                self._colorbar_pos.setCurrentIndex(idx)
        self._title_edit.setText(str(params.get("title") or ""))
        if "line_color" in params:
            self._line_color.setText(str(params["line_color"]))
        if "profile_color" in params:
            self._profile_color.setText(str(params["profile_color"]))
        if "strip_mm" in params:
            self._strip_mm.setText(str(params["strip_mm"]))
        if "y_range_mm" in params:
            self._y_range_mm.setText(str(params["y_range_mm"]))
        if "min_roi_width_mm" in params:
            self._min_roi_width_mm.setText(str(params["min_roi_width_mm"]))
        if "min_roi_height_mm" in params:
            self._min_roi_height_mm.setText(str(params["min_roi_height_mm"]))
        if "x_padding_mm" in params:
            self._x_padding_mm.setText(str(params["x_padding_mm"]))
        if "auto_crop" in params:
            self._auto_crop.setChecked(bool(params["auto_crop"]))
        from openfcd.core.profile import format_profile_x_range

        self._x_range_mm.setText(format_profile_x_range(params.get("x_range_mm")))
        self._clear_dirty()
