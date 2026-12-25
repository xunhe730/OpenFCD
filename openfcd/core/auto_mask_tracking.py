"""Geometry helpers for checking and converting automatically generated masks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from openfcd.io.annotation import PolygonData


def polygon_area(vertices: Iterable[Iterable[float]]) -> float:
    """Return the area in px² of a polygon given as (row, col) vertices."""
    pts = np.asarray(list(vertices), dtype=float)
    if pts.shape[0] < 3:
        return 0.0
    r = pts[:, 0]
    c = pts[:, 1]
    return float(abs(np.dot(c, np.roll(r, -1)) - np.dot(r, np.roll(c, -1))) * 0.5)


def polygon_metrics(poly: PolygonData) -> dict:
    """Return ``area``, vertex-mean ``centroid`` and ``bbox`` of a polygon.

    ``bbox`` is (row, col, height, width).
    """
    pts = poly.as_rc_array()
    if pts.size == 0:
        return {"area": 0.0, "centroid": (float("nan"), float("nan")), "bbox": (0.0, 0.0, 0.0, 0.0)}
    r0, c0 = pts.min(axis=0)
    r1, c1 = pts.max(axis=0)
    return {
        "area": polygon_area(poly.vertices),
        "centroid": (float(pts[:, 0].mean()), float(pts[:, 1].mean())),
        "bbox": (float(r0), float(c0), float(r1 - r0), float(c1 - c0)),
    }


def mask_quality_flags(cur: dict, prev: dict | None = None) -> list[str]:
    """Return plausibility flags that mark a mask for review rather than rejecting it."""
    flags: list[str] = []
    area = float(cur.get("area", 0.0) or 0.0)
    if area <= 0:
        flags.append("empty")
    bbox = cur.get("bbox", (0.0, 0.0, 0.0, 0.0))
    h = max(float(bbox[2]), 0.0)
    w = max(float(bbox[3]), 0.0)
    if min(h, w) <= 0:
        flags.append("degenerate_bbox")
    elif max(h, w) / max(min(h, w), 1e-9) > 20.0:
        flags.append("extreme_aspect")
    if prev is not None:
        prev_area = max(float(prev.get("area", 0.0) or 0.0), 1e-9)
        ratio = area / prev_area
        if ratio > 8.0 or ratio < 0.125:
            flags.append("area_jump")
        cy, cx = cur.get("centroid", (0.0, 0.0))
        py, px = prev.get("centroid", (0.0, 0.0))
        prev_bbox = prev.get("bbox", (0.0, 0.0, 1.0, 1.0))
        scale = max(float(prev_bbox[2]), float(prev_bbox[3]), 1.0)
        if float(np.hypot(float(cy) - float(py), float(cx) - float(px))) > 5.0 * scale:
            flags.append("center_jump")
    return flags


def encode_mask_rle(mask: np.ndarray) -> dict:
    """Encode a 2D boolean mask as row-major run lengths, starting with a zero run."""
    arr = np.asarray(mask, dtype=bool)
    flat = arr.reshape(-1)
    counts: list[int] = []
    last = False
    run = 0
    for value in flat:
        value = bool(value)
        if value == last:
            run += 1
        else:
            counts.append(run)
            run = 1
            last = value
    counts.append(run)
    return {
        "size": [int(arr.shape[0]), int(arr.shape[1])],
        "counts": counts,
        "order": "C",
        "starts_with": 0,
    }


def decode_mask_rle(rle: dict) -> np.ndarray:
    """Decode a mask produced in the format of :func:`encode_mask_rle`."""
    h, w = [int(v) for v in rle["size"]]
    values: list[np.ndarray] = []
    bit = bool(int(rle.get("starts_with", 0)))
    total = 0
    for count in rle.get("counts", []):
        n = int(count)
        if n < 0:
            raise ValueError("RLE counts must be non-negative")
        values.append(np.full(n, bit, dtype=bool))
        total += n
        bit = not bit
    if total != h * w:
        raise ValueError(f"RLE length {total} does not match mask size {h}x{w}")
    if not values:
        return np.zeros((h, w), dtype=bool)
    return np.concatenate(values).reshape((h, w))


def _canonicalize_vertices(vertices: list[list[float]]) -> list[list[float]]:
    """Return vertices with stable winding and start point, for deterministic output."""
    if len(vertices) < 3:
        return vertices
    pts = [[float(r), float(c)] for r, c in vertices]
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    if len(pts) < 3:
        return pts

    signed = 0.0
    for (r1, c1), (r2, c2) in zip(pts, pts[1:] + pts[:1]):
        signed += c1 * r2 - c2 * r1
    if signed < 0:
        pts.reverse()
    start = min(range(len(pts)), key=lambda i: (pts[i][0], pts[i][1]))
    return pts[start:] + pts[:start]


def mask_to_box_polygon(mask: np.ndarray, *, method: str = "min_area_rect") -> PolygonData | None:
    """Reduce a binary mask to one four-vertex body polygon.

    ``min_area_rect`` aligns the box with the principal axes of the mask pixels.
    Returns ``None`` for an empty mask.
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return None
    if method not in {"min_area_rect", "axis_aligned"}:
        raise ValueError("box method must be one of: min_area_rect, axis_aligned")

    rr, cc = np.nonzero(arr)
    if method == "axis_aligned" or rr.size < 3:
        r0, r1 = float(rr.min()), float(rr.max() + 1)
        c0, c1 = float(cc.min()), float(cc.max() + 1)
        vertices = [[r0, c0], [r0, c1], [r1, c1], [r1, c0]]
        return PolygonData(vertices=_canonicalize_vertices(vertices), label="body", visible=True)

    pts = np.column_stack([rr.astype(float), cc.astype(float)])
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order]
    coords = (pts - center) @ basis
    # The outermost pixels lie on the border; keep them inside despite rounding.
    lo = coords.min(axis=0) - 1e-6
    hi = coords.max(axis=0) + 1e-6
    corners_local = np.array(
        [
            [lo[0], lo[1]],
            [hi[0], lo[1]],
            [hi[0], hi[1]],
            [lo[0], hi[1]],
        ],
        dtype=float,
    )
    corners = corners_local @ basis.T + center
    vertices = [[float(r), float(c)] for r, c in corners]
    return PolygonData(vertices=_canonicalize_vertices(vertices), label="body", visible=True)


def mask_to_body_polygon(
    mask: np.ndarray,
    *,
    tolerance: float = 2.0,
    max_vertices: int = 128,
) -> PolygonData | None:
    """Outline the largest region of a binary mask as a body polygon.

    ``tolerance`` (px) controls the simplification of the contour. Returns
    ``None`` if there is no usable contour.
    """
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2 or not arr.any():
        return None
    from skimage.measure import approximate_polygon, find_contours, label, regionprops

    labels = label(arr)
    regions = regionprops(labels)
    if not regions:
        return None
    largest = max(regions, key=lambda reg: reg.area)
    component = labels == largest.label
    contours = find_contours(component.astype(float), 0.5)
    if not contours:
        return None
    contour = max(contours, key=len)
    simplified = approximate_polygon(contour, tolerance=tolerance)
    if len(simplified) < 3:
        simplified = contour
    if len(simplified) > max_vertices:
        step = max(1, int(np.ceil(len(simplified) / max_vertices)))
        simplified = simplified[::step]
    vertices = [[float(r), float(c)] for r, c in simplified]
    vertices = _canonicalize_vertices(vertices)
    if len(vertices) < 3:
        return None
    return PolygonData(vertices=vertices, label="body", visible=True)
