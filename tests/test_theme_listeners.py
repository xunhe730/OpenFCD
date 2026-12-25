"""Theme listeners of deleted widgets."""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtWidgets import QLabel

from openfcd.gui import tokens


def test_theme_change_skips_listeners_of_deleted_widgets(qapp) -> None:
    calls = []
    deleted, alive = QLabel(), QLabel()
    tokens.on_theme_changed(lambda: (calls.append("deleted"), deleted.setText("x")))
    tokens.on_theme_changed(lambda: (calls.append("alive"), alive.setText("x")))
    sip.delete(deleted)
    dark = tokens.is_dark
    try:
        tokens.set_dark_mode(not dark)
        assert sorted(calls) == ["alive", "deleted"]
        tokens.set_dark_mode(dark)
        assert sorted(calls) == ["alive", "alive", "deleted"]
    finally:
        tokens.set_dark_mode(dark)


def test_theme_colors_follow_the_theme(qapp) -> None:
    dark = tokens.is_dark
    before = tokens.BG_PRIMARY
    try:
        tokens.set_dark_mode(not dark)
        assert before != tokens.BG_PRIMARY
    finally:
        tokens.set_dark_mode(dark)
    assert before == tokens.BG_PRIMARY
