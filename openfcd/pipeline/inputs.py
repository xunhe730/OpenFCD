"""Derive pipeline inputs (optical geometry, reference image) from a project."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from openfcd.io.image import scan_frames
from openfcd.io.project import ProjectModel


def frame_calibration(pixel_per_mm: float, geom) -> dict:
    """Build the calibration attributes stored with each frame."""
    return {
        "pixel_per_mm": float(pixel_per_mm),
        "pattern_period_mm": float(geom.pattern_period_mm),
        "checker_cell_mm": float(geom.pattern_period_mm),
        "checker_cell_semantics": "single checker cell side length, not full black-white cycle",
        "alpha": float(geom.alpha),
        "h_p_eff_mm": float(geom.h_p_eff_mm),
        "eta_unit": "mm",
        "spatial_calibration_source": "carrier_detected",
    }


def build_geom_params(project: ProjectModel):
    """Derive optical geometry parameters from the project geometry."""
    from openfcd.geometry.optical import OpticalGeometry
    from openfcd.pipeline.compute import GeomParams

    og = OpticalGeometry(project.geometry)
    return GeomParams(
        pattern_period_mm=og.pattern_period_mm,
        alpha=og.alpha,
        h_p_eff_mm=og.h_p_eff_mm,
    )


def _reference_source_candidates(project: ProjectModel, project_dir: Path, src: str) -> list[Path]:
    """Return the files that ``src`` may refer to, in order of preference."""
    ref_path = Path(src)
    candidates = []
    # For an image source, prefer a .npy of the same stem in the project
    # directory: it keeps the full float64 data of a computed reference, of
    # which the image is only a preview.
    if ref_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
        candidates.append(project_dir / (ref_path.stem + ".npy"))
    if ref_path.is_absolute():
        candidates.append(ref_path)
    candidates.append(Path(project.data.frames_dir) / ref_path.name)
    candidates.append(project_dir / ref_path)
    return candidates


def find_reference_file(project: ProjectModel, project_dir: Path) -> Path | None:
    """Return the file that holds the reference image, or None if there is none yet."""
    from openfcd.core.reference_candidates import candidate_path

    ref_cfg = project.reference
    paths = [
        candidate_path(project_dir, c)
        for c in ref_cfg.candidates
        if c.get("id") == ref_cfg.active_id and c.get("kind") != "legacy"
    ]
    if ref_cfg.source:
        paths += _reference_source_candidates(project, project_dir, ref_cfg.source)
    elif ref_cfg.mode == "build":
        paths.append(project_dir / "reference_built.npy")
    return next((path for path in paths if path.is_file()), None)


def load_reference_source(project: ProjectModel, project_dir: Path, src: str) -> np.ndarray:
    """Resolve and load a reference image from an explicit source path/name."""
    from openfcd.pipeline.compute import load_gray

    candidates = _reference_source_candidates(project, project_dir, src)
    for path in candidates:
        if path.is_file():
            return np.load(path) if path.suffix.lower() == ".npy" else load_gray(path)
    tried = "\n".join(f"  Tried: {path}" for path in candidates)
    raise FileNotFoundError(f"Reference image not found: '{src}'\n{tried}")


def resolve_reference(project: ProjectModel, project_dir: Path) -> np.ndarray:
    """Return the reference image of a project.

    This is the active candidate if there is one, else ``reference.source``, else
    the image selected by ``reference.mode``. Mode ``build`` also saves the
    result as ``reference_built.npy`` in the project directory.
    """
    from openfcd.core.reference_candidates import ensure_legacy_candidate, load_active_candidate

    # An active candidate takes precedence. Projects that only set
    # reference.source get one in a copy, which leaves the project settings and
    # their fingerprint alone.
    project = project.model_copy(deep=True)
    ref_cfg = project.reference
    ensure_legacy_candidate(project, project_dir)
    active = load_active_candidate(project, project_dir)
    if active is not None:
        return active[0]
    mode = ref_cfg.mode

    if ref_cfg.source:
        return load_reference_source(project, project_dir, ref_cfg.source)

    if mode == "use_existing":
        raise ValueError("reference.mode='use_existing' but reference.source is empty")

    elif mode == "first_frame":
        from openfcd.pipeline.compute import load_gray

        frames = scan_frames(project.data.frames_dir, project.data.pattern)
        if not frames:
            raise FileNotFoundError("No frames found for first_frame reference mode")
        return load_gray(frames[0])

    elif mode == "build":
        from openfcd.core.reference_builder import build_reference

        params = ref_cfg.build_params
        ref_img = build_reference(
            frames_dir=Path(project.data.frames_dir),
            pattern=project.data.pattern,
            n=params.get("n", 100),
            stride=params.get("stride", 11),
            reducer=params.get("reducer", "median"),
        )
        cache_path = project_dir / "reference_built.npy"
        np.save(cache_path, ref_img)
        return ref_img

    else:
        raise ValueError(f"Unknown reference.mode: {mode!r}")
