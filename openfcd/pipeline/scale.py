"""Image scale of a project, measured on its checkerboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from openfcd.io.project import ProjectModel


def image_scale(image: np.ndarray, checker_cell_mm: float) -> float:
    """Return the scale of a checkerboard image in px/mm.

    Raises:
        RuntimeError: If no checkerboard pattern is found.
    """
    from openfcd.core.fcd import calculate_carriers, carriers_pixel_per_mm
    from openfcd.core.flatfield import flatfield_normalize

    flat = flatfield_normalize(image)
    return carriers_pixel_per_mm(calculate_carriers(flat - flat.mean()), checker_cell_mm)


@lru_cache(maxsize=8)
def _file_scale(path: Path, _mtime_ns: int, checker_cell_mm: float) -> float | None:
    from openfcd.pipeline.compute import load_gray

    image = np.load(path) if path.suffix.lower() == ".npy" else load_gray(path)
    try:
        return image_scale(image, checker_cell_mm)
    except RuntimeError:
        return None


def project_scale(project: ProjectModel, project_dir: Path) -> float | None:
    """Return the image scale of a project in px/mm.

    The scale is measured on the reference image, or on the first frame while
    the project has no reference on disk, and cached until that file changes.
    Returns None if there is no image or it shows no checkerboard.
    """
    from openfcd.io.image import scan_frames
    from openfcd.pipeline.inputs import find_reference_file

    path = find_reference_file(project, project_dir)
    if path is None:
        frames = scan_frames(project.data.frames_dir, project.data.pattern)
        if not frames:
            return None
        path = Path(frames[0])
    return _file_scale(path, path.stat().st_mtime_ns, float(project.geometry.pattern_period_mm))


def body_padding_px(annotation, px_per_mm: float | None) -> int:
    """Return the margin added around a body outline, in px.

    The margin is stored as a physical distance, ``dilate_cells * cell_mm``.
    Without a scale the outline is not widened.
    """
    if px_per_mm is None:
        return 0
    return max(0, int(annotation.dilate_cells * annotation.cell_mm * px_per_mm + 0.5))
