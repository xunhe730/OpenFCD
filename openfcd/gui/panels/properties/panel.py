"""Stacked container that shows the property panel matching the selected tree node."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QStackedWidget

from openfcd.gui import tokens
from openfcd.gui.panels.properties.compute import ComputePanel
from openfcd.gui.panels.properties.empty import _EmptyPanel
from openfcd.gui.panels.properties.image import ImagePropertiesPanel
from openfcd.gui.panels.properties.import_panel import ImportPanel
from openfcd.gui.panels.properties.run_summary import RunSummaryPanel
from openfcd.gui.panels.properties.viz_settings import VizSettingsPanel


class PropertiesPanel(QStackedWidget):
    """Switch sub-panels by tree node type and relay their signals."""

    # Signals relayed from the sub-panels
    set_ref_clicked = pyqtSignal()
    compute_frame_clicked = pyqtSignal()
    run_all_clicked = pyqtSignal()
    draw_roi_clicked = pyqtSignal()
    draw_mask_clicked = pyqtSignal()
    trace_body_edge_clicked = pyqtSignal()
    cancel_drawing_clicked = pyqtSignal()
    auto_mask_clicked = pyqtSignal()
    mask_mode_changed = pyqtSignal(str)
    auto_mask_next_clicked = pyqtSignal()
    auto_mask_mark_present_clicked = pyqtSignal()
    auto_mask_mark_partial_clicked = pyqtSignal()
    auto_mask_mark_absent_clicked = pyqtSignal()
    auto_mask_mark_skipped_clicked = pyqtSignal()
    auto_mask_redraw_clicked = pyqtSignal()
    auto_mask_infer_clicked = pyqtSignal()
    auto_mask_accept_clicked = pyqtSignal()
    auto_mask_cancel_clicked = pyqtSignal()
    clear_annotation_clicked = pyqtSignal()
    dilate_changed = pyqtSignal(float)
    highpass_sigma_changed = pyqtSignal(float)
    taper_alpha_changed = pyqtSignal(float)
    edge_nan_changed = pyqtSignal(float)
    small_hole_fill_changed = pyqtSignal(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(336)  # the widest sub-panel and its scroll bar

        self._empty = _EmptyPanel()
        self._import = ImportPanel()
        self._image_properties = ImagePropertiesPanel()
        self._compute = ComputePanel()
        self._run_summary = RunSummaryPanel()
        self._viz_settings = VizSettingsPanel()

        # The insertion order defines the indices in _KEY_MAP.
        self.addWidget(self._empty)  # 0
        self.addWidget(self._import)  # 1
        self.addWidget(self._image_properties)  # 2
        self.addWidget(self._compute)  # 3
        self.addWidget(self._run_summary)  # 4
        self.addWidget(self._viz_settings)  # 5

        self.setCurrentIndex(0)

        self._image_properties.set_ref_clicked.connect(self.set_ref_clicked)
        self._image_properties.compute_frame_clicked.connect(self.compute_frame_clicked)
        self._image_properties.draw_roi_clicked.connect(self.draw_roi_clicked)
        self._image_properties.draw_mask_clicked.connect(self.draw_mask_clicked)
        self._image_properties.trace_body_edge_clicked.connect(self.trace_body_edge_clicked)
        self._image_properties.cancel_drawing_clicked.connect(self.cancel_drawing_clicked)
        self._image_properties.auto_mask_clicked.connect(self.auto_mask_clicked)
        self._image_properties.mask_mode_changed.connect(self.mask_mode_changed)
        self._image_properties.auto_mask_next_clicked.connect(self.auto_mask_next_clicked)
        self._image_properties.auto_mask_mark_present_clicked.connect(
            self.auto_mask_mark_present_clicked
        )
        self._image_properties.auto_mask_mark_partial_clicked.connect(
            self.auto_mask_mark_partial_clicked
        )
        self._image_properties.auto_mask_mark_absent_clicked.connect(
            self.auto_mask_mark_absent_clicked
        )
        self._image_properties.auto_mask_mark_skipped_clicked.connect(
            self.auto_mask_mark_skipped_clicked
        )
        self._image_properties.auto_mask_redraw_clicked.connect(self.auto_mask_redraw_clicked)
        self._image_properties.auto_mask_infer_clicked.connect(self.auto_mask_infer_clicked)
        self._image_properties.auto_mask_accept_clicked.connect(self.auto_mask_accept_clicked)
        self._image_properties.auto_mask_cancel_clicked.connect(self.auto_mask_cancel_clicked)
        self._image_properties.clear_clicked.connect(self.clear_annotation_clicked)
        self._image_properties.dilate_changed.connect(self.dilate_changed)
        self._image_properties.highpass_sigma_changed.connect(self.highpass_sigma_changed)
        self._image_properties.taper_alpha_changed.connect(self.taper_alpha_changed)
        self._image_properties.edge_nan_changed.connect(self.edge_nan_changed)
        self._image_properties.small_hole_fill_changed.connect(self.small_hole_fill_changed)

        self._compute.run_all_clicked.connect(self.run_all_clicked)

        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self.setStyleSheet(f"background: {tokens.BG_SECONDARY};")

    _KEY_MAP = {
        "root": 0,
        "images": 1,
        "reference_image": 2,
        "image_frame": 2,
        "runs": 3,
        "run_item": 4,
        "scenes": 0,
        "scene_item": 5,
    }

    def show_figure_properties(self, key: str) -> None:
        """Show the sub-panel for the node type *key*, or the placeholder if unknown."""
        idx = self._KEY_MAP.get(key.lower(), 0)
        self.setCurrentIndex(idx)

    @property
    def import_panel(self) -> ImportPanel:
        return self._import

    @property
    def image_properties_panel(self) -> ImagePropertiesPanel:
        return self._image_properties

    @property
    def compute_panel(self) -> ComputePanel:
        return self._compute

    @property
    def run_summary_panel(self) -> RunSummaryPanel:
        return self._run_summary

    @property
    def viz_settings_panel(self) -> VizSettingsPanel:
        return self._viz_settings
