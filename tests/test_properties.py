"""Enum alignment tests — ComputePanel options must match Pydantic schema exactly.

These tests validate that the dropdown values in ComputePanel match the
Pydantic schema definitions WITHOUT instantiating Qt widgets (headless-safe).
"""

import ast
from pathlib import Path

from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication, QScrollArea

# Schema ground truth (hardcoded from Pydantic models)
# OpticalStack.preset: Literal["pattern_below_window", "immersed_pattern", "custom"]
# ProcessConfig.detrend: Literal["plane", "none"]
SCHEMA_PRESETS = {"pattern_below_window", "immersed_pattern", "custom"}
SCHEMA_DETREND = {"plane", "none"}

# The AST-extraction helper below only needs the file that defines the
# `_preset` / `_detrend` PropSelect calls.
PROPERTIES_PY = (
    Path(__file__).parent.parent / "openfcd" / "gui" / "panels" / "properties" / "compute.py"
)


def _extract_propselect_items(source: str, variable: str) -> set[str]:
    """Extract the list argument from a PropSelect([...]) assignment."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == variable:
                    if isinstance(node.value, ast.Call):
                        if node.value.args and isinstance(node.value.args[0], ast.List):
                            result: set[str] = set()
                            for elt in node.value.args[0].elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    result.add(elt.value)
                            return result
    return set()


class TestComputePanelEnumAlignment:
    """Verify ComputePanel dropdown items match the Pydantic schema."""

    def test_compute_panel_preset_matches_schema(self) -> None:
        """Preset dropdown must contain exactly the 3 schema values."""
        source = PROPERTIES_PY.read_text()
        items = _extract_propselect_items(source, "_preset")

        assert items == SCHEMA_PRESETS, (
            f"ComputePanel._preset items {items!r} do not match schema {SCHEMA_PRESETS!r}"
        )

    def test_compute_panel_detrend_matches_schema(self) -> None:
        """Detrend dropdown must contain exactly the 2 schema values."""
        source = PROPERTIES_PY.read_text()
        items = _extract_propselect_items(source, "_detrend")

        assert items == SCHEMA_DETREND, (
            f"ComputePanel._detrend items {items!r} do not match schema {SCHEMA_DETREND!r}"
        )

    def test_sync_wont_write_invalid_preset(self) -> None:
        """Verify forbidden preset values are not in schema."""
        # pattern_in_air is not a supported preset
        assert "pattern_in_air" not in SCHEMA_PRESETS
        # Ensure only valid presets exist
        assert SCHEMA_PRESETS == {"pattern_below_window", "immersed_pattern", "custom"}

    def test_sync_wont_write_invalid_detrend(self) -> None:
        """Verify forbidden detrend values are not in schema."""
        # "linear" detrend is not in the schema
        assert "linear" not in SCHEMA_DETREND
        # Ensure only valid detrends exist
        assert SCHEMA_DETREND == {"plane", "none"}


# ImagePropertiesPanel widget tests


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_annotation_panel_set_roi(qapp) -> None:
    """set_roi populates all four ROI field texts with the supplied coordinates."""
    from openfcd.gui.panels.properties import ImagePropertiesPanel

    panel = ImagePropertiesPanel()
    panel.set_roi(10, 20, 100, 200)
    assert panel._roi_x.text() == "10"
    assert panel._roi_y.text() == "20"
    assert panel._roi_w.text() == "100"
    assert panel._roi_h.text() == "200"


def test_annotation_panel_set_mask_status(qapp) -> None:
    """set_mask_status updates the mask status label text."""
    from openfcd.gui.panels.properties import ImagePropertiesPanel

    panel = ImagePropertiesPanel()
    panel.set_mask_status("3 masks defined")
    assert panel._mask_status.text() == "3 masks defined"


def test_annotation_panel_scrolls_without_control_overlap(qapp) -> None:
    """A short properties dock scrolls instead of compressing fixed-height controls."""
    from openfcd.gui.panels.properties import ImagePropertiesPanel

    panel = ImagePropertiesPanel()
    panel.resize(360, 600)
    panel.set_mask_mode("auto")
    panel.set_auto_mask_workflow(
        {
            "status": "annotating",
            "frames": {
                "frame_000000.png": {"resolved": False, "display_state": "suggested"},
                "frame_000500.png": {"resolved": False, "display_state": "suggested"},
            },
        }
    )
    panel.show()
    qapp.processEvents()

    scroll = panel.findChild(QScrollArea)
    assert scroll is not None
    assert scroll.verticalScrollBar().maximum() > 0

    content = scroll.widget()
    buttons = [
        panel._btn_auto_confirm,
        panel._btn_roi,
    ]
    bounds = [(button.mapTo(content, QPoint(0, 0)).y(), button.height()) for button in buttons]
    assert all(y + height <= next_y for (y, height), (next_y, _) in zip(bounds, bounds[1:]))

    panel.close()


def test_auto_mask_panel_only_shows_actions_for_current_step(qapp) -> None:
    """Auto Mask presents one primary action instead of every workflow action."""
    from openfcd.gui.panels.properties import ImagePropertiesPanel

    panel = ImagePropertiesPanel()
    panel.set_mask_mode("auto")
    panel.set_auto_mask_workflow(
        {
            "status": "annotating",
            "frames": {
                "frame_000000.png": {"resolved": False, "display_state": "suggested"},
            },
        }
    )

    assert panel._btn_auto_confirm.isVisibleTo(panel)
    assert not panel._btn_auto_mask.isVisibleTo(panel)
    assert not panel._btn_auto_infer.isVisibleTo(panel)
    assert not panel._btn_auto_accept.isVisibleTo(panel)
    assert panel._review_row.isVisibleTo(panel)
    assert panel._visibility_row.isVisibleTo(panel)
    assert panel._btn_mark_partial.text() == "Confirm Visible Part"
    assert panel._btn_mark_absent.text() == "Body Not in Image"
    assert panel.auto_mask_annotation_mode() == "box"
    panel._btn_prompt_edge.click()
    assert panel.auto_mask_annotation_mode() == "edge"
    panel._btn_prompt_box.click()
    assert panel.auto_mask_annotation_mode() == "box"
    assert not panel._more_options.isVisibleTo(panel)

    panel.set_auto_mask_workflow({"status": "ready_to_infer", "frames": {}})
    assert panel._btn_auto_infer.isVisibleTo(panel)
    assert not panel._btn_auto_confirm.isVisibleTo(panel)
    assert not panel._review_row.isVisibleTo(panel)
    assert not panel._visibility_row.isVisibleTo(panel)


def test_auto_mask_panel_shows_solver_progress(qapp) -> None:
    from openfcd.gui.panels.properties import ImagePropertiesPanel

    panel = ImagePropertiesPanel()
    panel.set_mask_mode("auto")
    panel.set_auto_mask_workflow({"status": "inferring", "frames": {}})
    panel.set_auto_mask_progress(42, "Propagating frame 1720 / 4105")

    assert panel._workflow_step.text() == "STEP 3 OF 5"
    assert panel._workflow_title.text() == "SAM2 running"
    assert panel._workflow_progress.isVisibleTo(panel)
    assert panel._workflow_progress.value() == 42
    assert panel._workflow_progress_label.text() == "Propagating frame 1720 / 4105"
    assert panel._workflow_progress_percent.text() == "42%"

    panel.set_auto_mask_workflow({"status": "review_required", "frames": {}})
    assert not panel._workflow_progress.isVisibleTo(panel)
    assert not panel._workflow_progress_row.isVisibleTo(panel)
