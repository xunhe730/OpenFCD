"""Resolve the opaque-body occlusion mask of one frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MaskResolution:
    """Body mask of one frame with its provenance; polygon vertices are (row, col)."""

    mask: np.ndarray
    source: str
    run_id: str | None
    visibility: str
    confidence: float | None
    auxiliary_polygon: np.ndarray | None


def fit_auto_mask_for_compute(
    raw_mask: np.ndarray,
    *,
    fit_mode: str,
    box_method: str = "min_area_rect",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply the fit mode to a segmentation mask; return the mask and box vertices.

    ``edge`` keeps the pixels as they are and returns no vertices. ``box``
    replaces them with a fitted rectangle, given as (row, col) vertices. An empty
    mask is returned unchanged. No dilation is applied.
    """
    mask = np.asarray(raw_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("Auto mask must be two-dimensional")
    if fit_mode == "edge" or not mask.any():
        return mask.copy(), None
    if fit_mode != "box":
        raise ValueError(f"Unsupported Auto Mask fit mode: {fit_mode}")

    from openfcd.core.auto_mask_tracking import mask_to_box_polygon
    from openfcd.core.mask import Polygon, polygon_mask

    fitted = mask_to_box_polygon(mask, method=box_method)
    if fitted is None:
        raise RuntimeError("Cannot fit a box to an empty or degenerate Auto Mask")
    vertices = np.asarray(fitted.vertices, dtype=float)
    box_mask = polygon_mask(
        mask.shape,
        Polygon([(float(row), float(col)) for row, col in vertices]),
        dilate_px=0,
    )
    return np.asarray(box_mask, dtype=bool), vertices


def _manual_mask(annotation: Any, frame_name: str, image_shape: tuple[int, int]) -> MaskResolution:
    from openfcd.core.mask import Polygon, polygon_mask
    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    vertices = resolve_body_polygon_for_frame(
        annotation,
        frame_idx=None,
        frame_name=frame_name,
    )
    if vertices is None:
        return MaskResolution(
            mask=np.zeros(image_shape, dtype=bool),
            source="none",
            run_id=None,
            visibility="absent",
            confidence=None,
            auxiliary_polygon=None,
        )
    polygon = np.asarray(vertices, dtype=float)
    mask = polygon_mask(
        image_shape,
        Polygon([(float(row), float(col)) for row, col in polygon]),
        dilate_px=0,
    )
    return MaskResolution(
        mask=np.asarray(mask, dtype=bool),
        source="manual",
        run_id=None,
        visibility="present",
        confidence=1.0,
        auxiliary_polygon=polygon,
    )


def active_auto_mask_run(project_dir: str | Path | None) -> str:
    """Return the ID of the accepted mask run of a project, or raise if there is none."""
    if project_dir is None:
        raise ValueError("Auto mask mode requires a project directory")
    from openfcd.io.auto_mask_store import AutoMaskStore

    active = AutoMaskStore(project_dir).load_active()
    if not active or not active.get("run_id"):
        raise RuntimeError("Auto mask mode has no accepted active run")
    return str(active["run_id"])


def resolve_robot_mask_for_frame(
    project_dir: str | Path | None,
    annotation: Any,
    frame_name: str,
    image_shape: tuple[int, int],
    *,
    mask_mode: str = "manual",
    mask_run_id: str | None = None,
) -> MaskResolution:
    """Return the body mask of a frame, before dilation.

    Auto mode reads the mask run ``mask_run_id``, by default the active one. The
    run must hold an accepted mask for this frame; masks are never carried over
    from other frames. Any other mode rasterizes the annotated polygon.
    """
    shape = (int(image_shape[0]), int(image_shape[1]))
    if mask_mode != "auto":
        return _manual_mask(annotation, frame_name, shape)
    run_id = mask_run_id or active_auto_mask_run(project_dir)

    from openfcd.io.auto_mask_store import AutoMaskStore

    store = AutoMaskStore(project_dir)
    frame = store.read_frame(run_id, frame_name, expected_shape=shape)
    if not frame.accepted:
        raise RuntimeError(f"Auto mask frame is not accepted: {frame_name}")
    if frame.visibility in {"absent", "skipped"}:
        mask = np.zeros(shape, dtype=bool)
    else:
        raw_mask = np.asarray(frame.robot_mask, dtype=bool)
        if not raw_mask.any():
            raise RuntimeError(f"Accepted {frame.visibility} auto mask is empty: {frame_name}")
        manifest = store.load_manifest(run_id)
        fit = manifest.get("fit", {}) or {}
        mask, auxiliary_polygon = fit_auto_mask_for_compute(
            raw_mask,
            fit_mode=str(fit.get("mode") or "edge"),
            box_method=str(fit.get("box_method") or "min_area_rect"),
        )
    if frame.visibility in {"absent", "skipped"}:
        auxiliary_polygon = None
    return MaskResolution(
        mask=mask,
        source=frame.source,
        run_id=run_id,
        visibility=frame.visibility,
        confidence=float(frame.confidence),
        auxiliary_polygon=auxiliary_polygon,
    )
