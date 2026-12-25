"""Body polygon lookup and body extent along a profile line."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from openfcd.core.profile.window import (
    ProfileLineLike,
    ProfileWindow,
    _line_basis,
)

__all__ = [
    "BodySource",
    "resolve_body_polygon",
]


BodySource = Literal["frame_polygon", "global_polygon", "fallback"]


def resolve_body_polygon(
    annotation: Any, frame_name: str | None
) -> tuple[list[tuple[float, float]] | None, BodySource]:
    """Return the visible body polygon as (row, col) vertices, and its source.

    A polygon of the named frame takes precedence over a global polygon. Without
    a visible polygon the result is ``(None, "fallback")``.
    """
    if annotation is not None and frame_name:
        for poly in getattr(annotation, "frame_polygons", {}).get(frame_name, []):
            if getattr(poly, "visible", False):
                return [(float(r), float(c)) for r, c in poly.vertices], "frame_polygon"
    if annotation is not None:
        for poly in getattr(annotation, "polygons", []):
            if getattr(poly, "visible", False):
                return [(float(r), float(c)) for r, c in poly.vertices], "global_polygon"
    return None, "fallback"


def _largest_nan_span(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    """Return the x extent of the longest run of non-finite ``y`` between finite values."""
    finite = np.flatnonzero(np.isfinite(y))
    gaps = np.diff(finite)
    if gaps.size == 0 or gaps.max() < 2:
        return None
    k = int(np.argmax(gaps))
    return float(x[finite[k] + 1]), float(x[finite[k + 1] - 1])


def _body_bbox_from_polygon(
    profile_line: ProfileLineLike | None,
    body_polygon_rc: list[tuple[float, float]] | None,
    px_per_mm: float,
) -> tuple[float, float, float, float] | None:
    if profile_line is None or not body_polygon_rc:
        return None
    center_r, center_c, unit_r, unit_c, normal_r, normal_c, _ = _line_basis(profile_line)
    points = np.asarray(body_polygon_rc, dtype=float)
    rel_r = points[:, 0] - center_r
    rel_c = points[:, 1] - center_c
    x = (rel_r * unit_r + rel_c * unit_c) / px_per_mm
    y = (rel_r * normal_r + rel_c * normal_c) / px_per_mm
    return float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmin(y)), float(np.nanmax(y))


def _nan_body_bbox(window: ProfileWindow) -> tuple[float, float, float, float] | None:
    finite = np.isfinite(window.eta)
    if finite.all() or not finite.any():
        return None
    # Rows and columns without any value lie outside the image.
    inside_rows = np.flatnonzero(finite.any(axis=1))
    inside_cols = np.flatnonzero(finite.any(axis=0))
    r0, c0 = inside_rows[0], inside_cols[0]
    nan_mask = ~finite[r0 : inside_rows[-1] + 1, c0 : inside_cols[-1] + 1]
    col_nan = np.mean(nan_mask, axis=0)
    row_nan = np.mean(nan_mask, axis=1)
    cols = np.where(col_nan > 0.20)[0]
    rows = np.where(row_nan > 0.05)[0]
    if len(cols) < 2 or len(rows) < 2:
        return None
    return (
        float(window.x_mm[c0 + cols[0]]),
        float(window.x_mm[c0 + cols[-1]]),
        float(window.y_mm[r0 + rows[0]]),
        float(window.y_mm[r0 + rows[-1]]),
    )
