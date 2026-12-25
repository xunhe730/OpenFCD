"""The scene settings panel offers only controls that have an effect."""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QPushButton

from openfcd.gui.panels.properties import VizSettingsPanel


@pytest.mark.parametrize(
    ("scene_type", "visible"), [("eta_map", False), ("profile", True), ("rms", False)]
)
def test_type_parameters_are_shown_only_for_profiles(qapp, scene_type: str, visible: bool) -> None:
    panel = VizSettingsPanel()

    panel.set_scene_type(scene_type)

    assert panel._type_group.isVisibleTo(panel) is visible


def test_settings_without_effect_are_not_offered_or_stored(qapp) -> None:
    panel = VizSettingsPanel()

    assert "alpha" not in panel.get_viz_params()
    assert "Export CSV" not in [b.text() for b in panel.findChildren(QPushButton)]


def test_limit_tooltips_describe_the_automatic_limits(qapp) -> None:
    panel = VizSettingsPanel()

    assert "0 for RMS" in panel._vmin.toolTip()
    assert "98th percentile of the absolute values" in panel._vmax.toolTip()
