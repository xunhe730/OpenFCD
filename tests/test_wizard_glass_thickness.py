"""The new-project wizard restores the last glass thickness, including zero."""

from __future__ import annotations

import pytest

from openfcd.gui.dialogs.new_project_wizard import NewProjectWizard
from openfcd.gui.preferences import UserPrefs


@pytest.mark.parametrize("thickness_mm", [0.0, 2.5])
def test_last_glass_thickness_is_restored(qapp, thickness_mm: float) -> None:
    prefs = UserPrefs(backend={})
    first = NewProjectWizard(prefs=prefs)
    first._glass_thickness.setValue(thickness_mm)
    first.persist_to_prefs()

    second = NewProjectWizard(prefs=prefs)

    assert second.glass_thickness_mm == pytest.approx(thickness_mm)


def test_default_glass_thickness_is_used_after_a_reset(qapp) -> None:
    prefs = UserPrefs(backend={})
    prefs.reset()

    assert NewProjectWizard(prefs=prefs).glass_thickness_mm == pytest.approx(3.0)
