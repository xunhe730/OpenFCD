"""Frames with an alpha channel, 16-bit frames and hidden companion files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from skimage.io import imsave
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.image import detect_pattern, scan_frames
from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.compute import load_gray
from tests.checkerboard_project import checkerboard, write_checkerboard_project


@pytest.mark.parametrize("channels", [1, 3])
def test_alpha_channel_is_ignored(tmp_path: Path, channels: int) -> None:
    gray = checkerboard((16, 24))
    color = np.repeat(gray[..., None], channels, axis=2)
    alpha = np.full((*gray.shape, 1), 128, np.uint8)
    imsave(tmp_path / "plain.png", color.squeeze())
    imsave(tmp_path / "alpha.png", np.concatenate([color, alpha], axis=2))
    np.testing.assert_array_equal(
        load_gray(tmp_path / "alpha.png"), load_gray(tmp_path / "plain.png")
    )


def test_hidden_files_are_not_frames(tmp_path: Path) -> None:
    for name in ("a_1.png", "._a_1.png", "._a_1.jpg", "._a_2.jpg"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in scan_frames(tmp_path, "*.png")] == ["a_1.png"]
    assert detect_pattern(tmp_path) == "*.png"


def test_16_bit_frames_are_not_saturated(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=1)
    for name, shift in (("ref.png", 0.0), ("frame_000.png", 0.1)):
        image = checkerboard((128, 160), shift).astype(np.uint16) * 16
        imsave(tmp_path / "frames" / name, image)
    outcome = CliRunner().invoke(app, ["run", str(project_dir), "--run-id", "r"])
    assert outcome.exit_code == 0, outcome.output
    results = HDF5ResultStore.open(project_dir / "runs/r/results.h5", mode="r")
    assert results.read_frame_attrs("default", 0)["saturated_ratio"] == 0.0
    results.close()


def test_unreadable_image_is_named(tmp_path: Path) -> None:
    broken = tmp_path / "frame_007.tif"
    broken.write_bytes(b"II*\x00")
    with pytest.raises(OSError, match="frame_007.tif"):
        load_gray(broken)
