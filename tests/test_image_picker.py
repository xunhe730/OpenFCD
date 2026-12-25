"""Tests for ImagePickerDialog."""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication, QPushButton

from openfcd.gui.dialogs.image_picker import ImagePickerDialog


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_image_picker_dialog_construction(tmp_path: Path) -> None:
    """Dialog can be constructed with a list of temporary paths."""
    _qapp = _app()
    frames = [tmp_path / f"img{i:04d}.jpg" for i in range(5)]

    dialog = ImagePickerDialog(frames=frames)

    assert dialog is not None
    assert len(dialog.selected_frames) == 5
    dialog.close()


def test_select_all_checks_every_item(tmp_path: Path) -> None:
    """Select All makes all items checked."""
    _qapp = _app()
    frames = [tmp_path / f"img{i:04d}.jpg" for i in range(8)]

    dialog = ImagePickerDialog(frames=frames)
    # Start with a clean slate: deselect all first
    dialog._deselect_all()
    assert len(dialog.selected_indices()) == 0

    dialog._select_all()
    assert len(dialog.selected_indices()) == 8
    dialog.close()


def test_deselect_all_unchecks_every_item(tmp_path: Path) -> None:
    """Deselect All makes all items unchecked."""
    _qapp = _app()
    frames = [tmp_path / f"img{i:04d}.jpg" for i in range(6)]

    dialog = ImagePickerDialog(frames=frames)
    # All should be checked by default
    assert len(dialog.selected_indices()) == 6

    dialog._deselect_all()
    assert len(dialog.selected_indices()) == 0
    dialog.close()


@pytest.mark.parametrize("button", ["OK", "Cancel"])
def test_thumbnail_loading_stops_when_the_dialog_is_dismissed(tmp_path: Path, button: str) -> None:
    _qapp = _app()
    image = QImage(400, 300, QImage.Format.Format_RGB32)
    image.fill(0)
    frames = [tmp_path / f"img{i:04d}.png" for i in range(300)]
    for frame in frames:
        image.save(str(frame))

    dialog = ImagePickerDialog(frames=frames)
    dialog.show()
    assert dialog._worker.isRunning()
    next(b for b in dialog.findChildren(QPushButton) if b.text() == button).click()

    assert not dialog._worker.isRunning()
    assert not dialog.isVisible()


def test_frames_can_start_unchecked(tmp_path: Path) -> None:
    _qapp = _app()
    frames = [tmp_path / f"img{i:04d}.jpg" for i in range(4)]
    dialog = ImagePickerDialog(frames=frames, unchecked=[0, 3])
    assert dialog.selected_indices() == [1, 2]
    dialog.close()
