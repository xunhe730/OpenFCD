from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from openfcd.gui.scenes.eta_map import EtaMap

_QT_APP: QApplication | None = None


def _app() -> QApplication:
    global _QT_APP
    _QT_APP = QApplication.instance() or QApplication([])
    return _QT_APP


def test_eta_map_uses_matplotlib_only() -> None:
    _qapp = _app()
    widget = EtaMap()

    # matplotlib-only: _canvas and _ax must exist, no pyqtgraph
    assert getattr(widget, "_canvas", None) is not None
    assert getattr(widget, "_ax", None) is not None
    assert getattr(widget, "_fig", None) is not None


def test_eta_map_set_data_renders_heatmap() -> None:
    _qapp = _app()
    widget = EtaMap()

    data = np.arange(100, dtype=float).reshape(10, 10)
    widget.set_data(data)

    assert widget._ax is not None
    assert len(widget._ax.images) == 1
    rendered = widget._ax.images[0].get_array()
    assert rendered.shape == (10, 10)
    assert widget._cb is not None
    assert widget._cb.ax.yaxis.label.get_text() == "η [mm]"
    assert widget._cb.ax.yaxis.label.get_color()


def test_eta_map_preserves_full_frame_nan_canvas_by_default() -> None:
    _qapp = _app()
    widget = EtaMap()

    data = np.full((20, 30), np.nan)
    data[5:15, 8:18] = 1.0
    widget.set_data(data, colorbar="none")

    rendered = widget._ax.images[0].get_array()
    assert rendered.shape == (20, 30)
    assert widget._cb is None


def test_eta_map_can_explicitly_crop_full_frame_nan_canvas() -> None:
    _qapp = _app()
    widget = EtaMap()

    data = np.full((20, 30), np.nan)
    data[5:15, 8:18] = 1.0
    widget.set_data(data, colorbar="none", crop_to_valid=True)

    rendered = widget._ax.images[0].get_array()
    assert rendered.shape == (12, 12)
    assert widget._cb is None


def test_eta_map_accepts_custom_colorbar_label() -> None:
    _qapp = _app()
    widget = EtaMap()

    widget.set_data(np.ones((4, 4)), colorbar_label="η RMS [mm]")

    assert widget._cb is not None
    assert widget._cb.ax.yaxis.label.get_text() == "η RMS [mm]"
