"""Frames are listed in recording order."""

from __future__ import annotations

from pathlib import Path

import pytest

from openfcd.io.image import scan_frames


@pytest.mark.parametrize(
    "names",
    [
        ["Img9.jpg", "Img10.jpg", "Img100.jpg"],
        ["cam1_0001.jpg", "cam1_0002.jpg", "cam1_0010.jpg"],
        ["run2_9.jpg", "run2_10.jpg", "run10_1.jpg"],
        ["a.jpg", "b10.jpg", "b9.jpg"],
    ],
)
def test_scan_frames_order(tmp_path: Path, names: list[str]) -> None:
    for name in reversed(names):
        (tmp_path / name).touch()
    assert [path.name for path in scan_frames(tmp_path, "*.jpg")] == names
