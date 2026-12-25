"""Shared pytest fixtures for all tests."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(scope="session")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolated_preferences(monkeypatch):
    """Keep the tests away from the preferences of the person running them."""
    from openfcd.gui import preferences

    monkeypatch.setattr(preferences, "_singleton", preferences.UserPrefs({}))
