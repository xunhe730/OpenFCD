"""Small synthetic projects for tests that run the whole pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.io import imsave

from openfcd.io.project import OpticalLayer
from openfcd.io.store import FileSessionStore


def checkerboard(shape: tuple[int, int], shift: float = 0.0) -> np.ndarray:
    """Return an 8-bit checkerboard image with a period of 8 px, shifted along x."""
    y, x = np.mgrid[: shape[0], : shape[1]]
    pattern = np.sin(2 * np.pi * (x + shift) / 8) * np.sin(2 * np.pi * y / 8)
    return (pattern * 50 + 128).astype(np.uint8)


def write_checkerboard_project(
    parent: Path, n_frames: int = 3, shape: tuple[int, int] = (128, 160)
) -> Path:
    """Create a project with one reference image and ``n_frames`` shifted frames."""
    frames_dir = parent / "frames"
    frames_dir.mkdir(parents=True)
    imsave(frames_dir / "ref.png", checkerboard(shape))
    for i in range(n_frames):
        imsave(frames_dir / f"frame_{i:03d}.png", checkerboard(shape, shift=0.1 * (i + 1) ** 2))

    project_dir = parent / "project.ofcd"
    store = FileSessionStore.new(project_dir, "checkerboard")
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "frame_*.png"
    store.project.reference.mode = "use_existing"
    store.project.reference.source = "ref.png"
    store.project.geometry.optical_stack.layers = [
        OpticalLayer(thickness_mm=12.0, medium="water", n=1.333)
    ]
    store.project.to_yaml(project_dir / "project.yaml")
    store.save()
    return project_dir
