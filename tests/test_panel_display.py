"""Panels show complete, current content in both themes."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QScrollArea

from openfcd.gui import tokens
from openfcd.gui.panels import PropertiesPanel
from openfcd.gui.widgets.preview_widget import PreviewWidget
from openfcd.gui.widgets.status_bar import StatusBar
from openfcd.gui.widgets.toolbar import Toolbar


@pytest.fixture
def switch_theme(qapp):
    dark = tokens.is_dark
    yield lambda: tokens.set_dark_mode(not tokens.is_dark)
    tokens.set_dark_mode(dark)


def test_every_property_page_fits_the_narrowest_panel(qapp) -> None:
    panel = PropertiesPanel()
    panel.viz_settings_panel.load_viz_params("profile", {})
    for page in (
        panel.image_properties_panel,
        panel.viz_settings_panel,
        panel.run_summary_panel,
    ):
        scroll = page.findChild(QScrollArea)
        needed = (
            scroll.widget().minimumSizeHint().width()
            + scroll.verticalScrollBar().sizeHint().width()
        )
        assert needed <= panel.minimumWidth(), type(page).__name__


def test_image_panel_follows_the_theme(switch_theme) -> None:
    properties = PropertiesPanel()
    panel = properties.image_properties_panel
    switch_theme()
    for spin_box in (panel._dilate_spin, panel._hp_spin, panel._edge_nan_spin):
        assert tokens.BG_TERTIARY in spin_box.styleSheet()
    assert tokens.TEXT_SECONDARY in panel._manual_hint.styleSheet()


def test_preview_colorbar_follows_the_theme(switch_theme) -> None:
    preview = PreviewWidget()
    preview._on_eta_overlay_rendered(-1.0, 1.0, "RdBu_r")
    preview.set_colorbar(True)
    before = preview._colorbar_label.pixmap().toImage()
    switch_theme()
    assert preview._colorbar_label.pixmap().toImage() != before


def test_preview_button_looks_enabled_as_soon_as_it_is(qapp) -> None:
    toolbar = Toolbar()
    button = toolbar._btn_preview_toggle
    toolbar.set_preview_available(True)
    enabled = button.styleSheet()
    toolbar.set_preview_available(False)
    assert button.styleSheet() != enabled
    toolbar.set_preview_available(True)
    assert button.styleSheet() == enabled


def test_status_bar_replaces_its_items_at_once(qapp) -> None:
    bar = StatusBar()
    bar.set_items(["Ready", "", "3 frames"])
    replaced = list(bar._labels)
    bar.set_items(["Ready", "", "Run complete"])
    assert [label.text() for label in bar._labels] == ["Ready", "│", "Run complete"]
    assert all(label.isHidden() for label in replaced)


def test_auto_mask_card_counts_only_the_suggested_frames(qapp) -> None:
    properties = PropertiesPanel()
    panel = properties.image_properties_panel
    panel.set_auto_mask_workflow(
        {
            "status": "annotating",
            "frames": {
                "a.png": {"suggested": True, "display_state": "suggested"},
                "b.png": {"suggested": False, "display_state": "unset"},
                "c.png": {"suggested": True, "display_state": "present", "resolved": True},
            },
        }
    )
    assert panel._workflow_detail.text().startswith("1 suggested frame remaining")


def test_run_without_a_recorded_duration_shows_no_duration(qapp) -> None:
    properties = PropertiesPanel()
    panel = properties.run_summary_panel
    panel.set_run_info("success", "3", "—", "abc")
    assert panel._duration.parentWidget().isHidden()
    panel.set_run_info("success", "3", "4.0 s", "abc")
    assert not panel._duration.parentWidget().isHidden()


@pytest.fixture
def roi_preview(qapp, tmp_path):
    image = QImage(100, 80, QImage.Format.Format_RGB888)
    image.fill(0)
    image.save(str(tmp_path / "frame.png"))
    preview = PreviewWidget()
    preview.set_image(tmp_path / "frame.png")
    preview.start_roi_mode()
    completed = []
    preview.roi_completed.connect(lambda *roi: completed.append(roi))
    return preview, completed


def test_region_is_limited_to_the_image(roi_preview) -> None:
    preview, completed = roi_preview
    preview._view._click_points = [QPointF(-15, -5), QPointF(50, 200)]
    preview._view._complete_roi()
    assert completed == [(0, 0, 80, 50)]


def test_two_clicks_on_one_spot_set_no_region(roi_preview) -> None:
    preview, completed = roi_preview
    preview._view._click_points = [QPointF(10, 10), QPointF(10, 10)]
    preview._view._complete_roi()
    assert completed == []
    assert len(preview._view._click_points) == 1
