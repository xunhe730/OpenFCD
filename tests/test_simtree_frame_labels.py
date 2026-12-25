"""Labels, menus and theme of the project tree."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QApplication, QMenu

from openfcd.gui import tokens
from openfcd.gui.panels.sim_tree import SimTree
from openfcd.io.scene import SceneSpec, SceneType


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tree(qapp):
    widget = SimTree()
    widget.populate_from_session("project", [Path(f"/tmp/{i}.png") for i in range(3)], ref_index=0)
    yield widget
    tokens.set_dark_mode(False)


def _labels(tree) -> list[str]:
    return [tree._frame_items_by_index[i].text(0) for i in range(3)]


def test_reference_is_marked_when_a_project_opens(tree) -> None:
    assert _labels(tree) == ["0.png  [ref]", "1.png", "2.png"]


def test_changing_the_reference_keeps_disabled_and_mask_marks(tree) -> None:
    tree.set_frame_disabled(1, True)
    tree.set_frame_mask_states(
        {"1.png": {"display_state": "accepted"}, "2.png": {"display_state": "failed"}}
    )
    tree.update_ref_mark(2)
    assert _labels(tree) == [
        "0.png",
        "1.png  [disabled · accepted]",
        "2.png  [ref · failed]",
    ]

    tree.update_reference_path_mark("built.jpg")
    assert _labels(tree) == ["0.png", "1.png  [disabled · accepted]", "2.png  [failed]"]


def test_theme_change_restyles_the_tree(tree) -> None:
    assert tokens.BG_SECONDARY in tree.styleSheet()
    tokens.set_dark_mode(True)
    assert tokens.BG_SECONDARY in tree.styleSheet()
    assert tree._frame_items_by_index[1].foreground(0).color() == QColor(tokens.TEXT_PRIMARY)


def test_context_menus_offer_only_working_actions(tree, monkeypatch) -> None:
    tree.populate_scenes([SceneSpec(id="s", name="Wake", type=SceneType.RMS, frame_indices=[0])])
    menus: list[list[str]] = []
    monkeypatch.setattr(
        QMenu,
        "exec",
        lambda menu, *_: menus.append([a.text() for a in menu.actions() if not a.isSeparator()]),
    )
    runs = tree._find_or_create_parent("Runs")
    scene = tree.find_scene_item("s")
    for item in (runs, scene):
        monkeypatch.setattr(tree, "itemAt", lambda _pos, item=item: item)
        tree._on_context_menu(QPoint(0, 0))

    assert menus == [["Delete", "Duplicate", "Export PNG…", tree._reveal_label()]]
