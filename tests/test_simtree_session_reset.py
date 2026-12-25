"""SimTree must drop stale disabled-frame state when a new session loads."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from openfcd.gui.panels.sim_tree import ROLE_NODE_TYPE, NodeType, SimTree


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def _images_parent(tree: SimTree):
    root = tree.topLevelItem(0)
    return next(
        root.child(index)
        for index in range(root.childCount())
        if root.child(index).data(0, ROLE_NODE_TYPE) == NodeType.IMAGES
    )


def test_populate_from_session_resets_disabled_indices(qapp):
    tree = SimTree()
    frames_a = [Path(f"/tmp/A{i:04d}.png") for i in range(4)]
    tree.populate_from_session("A", frames_a, ref_index=-1)
    tree.set_frame_disabled(1, True)
    tree.set_frame_disabled(2, True)
    assert tree.disabled_indices == frozenset({1, 2})

    # Simulate "click New" → re-populate with a fresh frame list.
    frames_b = [Path(f"/tmp/B{i:04d}.png") for i in range(3)]
    tree.populate_from_session("B", frames_b, ref_index=-1)
    assert tree.disabled_indices == frozenset()


def test_populate_skeleton_resets_disabled_indices(qapp):
    tree = SimTree()
    tree.populate_from_session("A", [Path("/tmp/x.png")], ref_index=-1)
    tree.set_frame_disabled(0, True)
    assert tree.disabled_indices == frozenset({0})
    tree.populate("blank")
    assert tree.disabled_indices == frozenset()


def test_large_image_branch_starts_collapsed(qapp):
    tree = SimTree()
    frames = [
        Path(f"/tmp/frame_{index:06d}.png") for index in range(tree._AUTO_EXPAND_FRAME_LIMIT + 1)
    ]

    tree.populate_from_session("large", frames, ref_index=-1)

    parent = _images_parent(tree)
    assert parent.childCount() == 1
    assert "Expand to load" in parent.child(0).text(0)
    assert not parent.isExpanded()
    assert tree._frame_items_by_index == {}

    parent.setExpanded(True)

    assert parent.childCount() == len(frames)
    assert set(tree._frame_items_by_index) == set(range(len(frames)))


def test_small_image_branch_stays_expanded(qapp):
    tree = SimTree()
    frames = [Path(f"/tmp/frame_{index:06d}.png") for index in range(3)]

    tree.populate_from_session("small", frames, ref_index=-1)

    assert _images_parent(tree).isExpanded()


def test_frame_disabled_refresh_uses_index_map(qapp):
    tree = SimTree()
    frames = [Path(f"/tmp/frame_{index:06d}.png") for index in range(4)]
    tree.populate_from_session("mapped", frames, ref_index=-1)

    assert set(tree._frame_items_by_index) == {0, 1, 2, 3}
    tree.set_frame_disabled(2, True)

    item = tree._frame_items_by_index[2]
    assert item.foreground(0).color().isValid()


def test_disabled_visual_overrides_accepted_mask_badge(qapp):
    tree = SimTree()
    frames = [Path("/tmp/frame_000000.png")]
    tree.populate_from_session("accepted", frames, ref_index=-1)
    tree.set_frame_mask_states({"frame_000000.png": {"display_state": "accepted"}})

    tree.set_frame_disabled(0, True)

    item = tree._frame_items_by_index[0]
    assert "[disabled · accepted]" in item.text(0)
    assert "excluded from" in item.toolTip(0)
    assert tree.disabled_indices == frozenset({0})


def test_lazy_frame_disabled_applies_when_expanded(qapp):
    tree = SimTree()
    frames = [
        Path(f"/tmp/frame_{index:06d}.png") for index in range(tree._AUTO_EXPAND_FRAME_LIMIT + 5)
    ]
    tree.populate_from_session("lazy", frames, ref_index=-1)
    tree.set_frame_disabled(2, True)

    assert 2 not in tree._frame_items_by_index

    parent = _images_parent(tree)
    parent.setExpanded(True)

    assert 2 in tree._frame_items_by_index
    assert tree._frame_items_by_index[2].foreground(0).color().isValid()
