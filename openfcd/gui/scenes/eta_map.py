"""Matplotlib heatmap widget for the surface height field η."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from openfcd.core.eta_view import (
    compute_eta_color_range as _eta_view_color_range,
)
from openfcd.core.eta_view import (
    crop_to_valid as _eta_view_crop,
)
from openfcd.gui import tokens
from openfcd.gui.widgets.mpl_canvas import CompactCanvas


class EtaMap(QWidget):
    """Show a 2D η array as a full-canvas heatmap with a colorbar."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._fig = Figure()
        self._ax = self._fig.add_subplot(111)
        self._canvas = CompactCanvas(self._fig)
        self._canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._canvas, 1)

        self._im = None
        self._cb = None
        self._layout_key: str | None = None
        tokens.on_theme_changed(self._on_theme_changed)
        self._apply_dark_style()

    def _on_theme_changed(self) -> None:
        self._apply_dark_style()
        self._style_colorbar(None)
        self._canvas.draw_idle()

    def _apply_dark_style(self) -> None:
        try:
            bg = tokens.BG_PRIMARY.lstrip("#")
            r = int(bg[0:2], 16) / 255
            g = int(bg[2:4], 16) / 255
            b = int(bg[4:6], 16) / 255
            self._fig.patch.set_facecolor((r, g, b))
            self._ax.set_facecolor((r, g, b))
        except Exception:
            pass

    def clear(self, message: str | None = None) -> None:
        """Remove the heatmap and optionally show a centred message."""
        self._fig.clear()
        self._ax = self._fig.add_subplot(111)
        self._cb = None
        self._im = None
        self._layout_key = None
        self._ax.set_axis_off()
        if message:
            self._ax.text(
                0.5,
                0.5,
                message,
                transform=self._ax.transAxes,
                ha="center",
                va="center",
                color=tokens.TEXT_MUTED,
                fontsize=11,
            )
        self._apply_dark_style()
        self._canvas.draw_idle()

    def _configure_axes(self, colorbar: str):
        self._fig.clear()
        if colorbar == "bottom":
            gs = self._fig.add_gridspec(
                2,
                1,
                height_ratios=[1.0, 0.045],
                hspace=0.08,
                left=0.04,
                right=0.98,
                bottom=0.13,
                top=0.98,
            )
            self._ax = self._fig.add_subplot(gs[0, 0])
            cax = self._fig.add_subplot(gs[1, 0])
        elif colorbar == "right":
            gs = self._fig.add_gridspec(
                1,
                2,
                width_ratios=[1.0, 0.045],
                wspace=0.06,
                left=0.04,
                right=0.88,
                bottom=0.04,
                top=0.98,
            )
            self._ax = self._fig.add_subplot(gs[0, 0])
            cax = self._fig.add_subplot(gs[0, 1])
        else:
            self._ax = self._fig.add_axes([0.04, 0.04, 0.94, 0.94])
            cax = None
        self._cb = None
        self._im = None
        self._layout_key = colorbar
        return cax

    def _set_image_bounds(self, data: np.ndarray) -> None:
        if self._im is None:
            return
        h, w = data.shape[:2]
        self._im.set_extent((-0.5, w - 0.5, h - 0.5, -0.5))
        self._ax.set_xlim(-0.5, w - 0.5)
        self._ax.set_ylim(h - 0.5, -0.5)

    def _style_colorbar(self, label: str | None) -> None:
        if self._cb is None:
            return
        if label:
            self._cb.set_label(label, color=tokens.TEXT_SECONDARY, fontsize=9)
        self._cb.ax.tick_params(colors=tokens.TEXT_MUTED, labelsize=8)
        self._cb.ax.yaxis.label.set_color(tokens.TEXT_SECONDARY)
        self._cb.ax.xaxis.label.set_color(tokens.TEXT_SECONDARY)
        try:
            self._cb.outline.set_edgecolor(tokens.BORDER_SUBTLE)
        except Exception:
            pass

    def set_data(
        self,
        eta: np.ndarray | None,
        colormap: str = "RdBu_r",
        *,
        vmin: float | None = None,
        vmax: float | None = None,
        colorbar: str = "right",
        colorbar_label: str | None = "η [mm]",
        crop_to_valid: bool = False,
    ) -> None:
        """Render a 2D array (rows, columns), labelled as η in mm by default.

        Limits left as ``None`` are derived from the 98th percentile of the
        absolute values, symmetric about zero. ``colorbar`` is ``"right"`` or
        ``"bottom"``; any other value hides it. NaN pixels are transparent.
        """
        if eta is None or eta.size == 0:
            self.clear("No data")
            return
        data = np.asarray(eta, dtype=np.float64)
        if crop_to_valid:
            data = _eta_view_crop(data)

        viz_stub = type("_VizStub", (), {"eta_vmin_mm": vmin, "eta_vmax_mm": vmax})()
        vmin, vmax = _eta_view_color_range(data, viz_stub, cmap=colormap)

        cmap = colormaps.get_cmap(colormap).copy()
        cmap.set_bad((0, 0, 0, 0))
        if self._im is None or self._layout_key != colorbar:
            cax = self._configure_axes(colorbar)
            self._im = self._ax.imshow(
                data,
                cmap=cmap,
                aspect="equal",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )
            if cax is not None:
                orientation = "horizontal" if colorbar == "bottom" else "vertical"
                self._cb = self._fig.colorbar(self._im, cax=cax, orientation=orientation)
                self._style_colorbar(colorbar_label)
            self._ax.set_axis_off()
            self._apply_dark_style()
        else:
            self._im.set_data(data)
            self._im.set_cmap(cmap)
            self._im.set_clim(vmin, vmax)
            self._set_image_bounds(data)
            if self._cb is not None:
                self._cb.update_normal(self._im)
                self._style_colorbar(colorbar_label)
        self._canvas.draw_idle()  # draw() could re-enter during a paint
