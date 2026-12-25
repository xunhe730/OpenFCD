"""Context-sensitive property panels shown in the right rail."""

from __future__ import annotations

from openfcd.gui.panels.properties.compute import ComputePanel
from openfcd.gui.panels.properties.empty import _EmptyPanel
from openfcd.gui.panels.properties.image import ImagePropertiesPanel
from openfcd.gui.panels.properties.import_panel import ImportPanel
from openfcd.gui.panels.properties.panel import PropertiesPanel
from openfcd.gui.panels.properties.run_summary import RunSummaryPanel
from openfcd.gui.panels.properties.viz_settings import VizSettingsPanel
from openfcd.gui.widgets.prop_widgets import (
    PropGroup,
    PropInput,
    PropSelect,
)

__all__ = [
    "PropertiesPanel",
    "ImagePropertiesPanel",
    "ComputePanel",
    "RunSummaryPanel",
    "VizSettingsPanel",
    "ImportPanel",
    "_EmptyPanel",
    "PropGroup",
    "PropInput",
    "PropSelect",
]
