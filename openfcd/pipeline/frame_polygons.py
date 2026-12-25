"""Lookup of the body polygon of a frame.

``AnnotationSchema.frame_polygons`` is keyed by frame file name. Some callers
only have a numeric frame id, so both are accepted.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _visible_body_polygon(polygons: list[Any]) -> np.ndarray | None:
    for poly in polygons:
        if not getattr(poly, "visible", True):
            continue
        if getattr(poly, "label", "body") != "body":
            continue
        if getattr(poly, "vertex_count", 0) < 3:
            continue
        return poly.as_rc_array()
    return None


def resolve_body_polygon_for_frame(
    annotation: Any,
    *,
    frame_idx: int | str | None,
    frame_name: str | None = None,
) -> np.ndarray | None:
    """Return the visible body polygon of a frame as (row, col) vertices, or None.

    The lookup tries ``frame_name``, then ``frame_idx`` (annotation files keyed
    by index), then the project-wide ``annotation.polygons``.
    """
    if annotation is None:
        return None
    frame_polygons = getattr(annotation, "frame_polygons", {}) or {}
    keys: list[str] = []
    if frame_name:
        keys.append(str(frame_name))
    if frame_idx is not None:
        keys.append(str(frame_idx))
    for key in keys:
        poly = _visible_body_polygon(list(frame_polygons.get(key, [])))
        if poly is not None:
            return poly
    poly = _visible_body_polygon(list(getattr(annotation, "polygons", []) or []))
    return poly
