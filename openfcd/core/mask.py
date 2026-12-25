"""Detect and rasterize opaque bodies that occlude the pattern."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from skimage.morphology import dilation, disk, erosion

from openfcd.core.fcd import carrier_amplitude
from openfcd.core.types import Carrier


@dataclass
class Box:
    """Axis-aligned box in image pixels."""

    row0: int
    col0: int
    height: int
    width: int


@dataclass
class Polygon:
    """Closed polygon in image pixels."""

    vertices: list  # [(row, col), ...]

    @classmethod
    def from_box(cls, b: Box) -> Polygon:
        r0, c0 = b.row0, b.col0
        r1, c1 = r0 + b.height, c0 + b.width
        return cls([(r0, c0), (r0, c1), (r1, c1), (r1, c0)])

    def shifted(self, drow: int, dcol: int) -> Polygon:
        return Polygon([(v[0] + drow, v[1] + dcol) for v in self.vertices])


def auto_mask(
    img: np.ndarray,
    carriers: Sequence[Carrier],
    threshold_ratio: float = 0.35,
    dilate_px: int = 8,
) -> np.ndarray:
    """Return a boolean mask of occluded pixels.

    Pixels with a carrier amplitude below ``threshold_ratio`` times the median
    are masked. The result is cleared of speckles and dilated by ``dilate_px``.
    """
    energy = carrier_amplitude(img, carriers)
    pos = energy[energy > 0]
    ref = float(np.median(pos)) if pos.size else 1.0
    raw = energy < (threshold_ratio * ref)
    raw = erosion(raw, disk(2))  # remove speckles
    if raw.any():
        raw = dilation(raw, disk(dilate_px))
    return raw


def detect_filament_occluders(
    img: np.ndarray,
    carriers: Sequence[Carrier],
    *,
    threshold_ratio: float = 0.78,
    min_area_px: int = 12,
    min_length_px: int = 10,
    max_width_px: int = 14,
    min_aspect: float = 2.5,
    dilate_px: int = 2,
) -> np.ndarray:
    """Detect thin elongated occluders such as wires.

    Such regions show a collapsed carrier amplitude along a narrow filament.
    The raw mask is not eroded, because erosion would erase them.
    """
    from skimage.measure import label, regionprops

    energy = carrier_amplitude(img, carriers)
    pos = energy[energy > 0]
    ref = float(np.median(pos)) if pos.size else 1.0
    raw = energy < (threshold_ratio * ref)

    lab = label(raw.astype(np.uint8))
    out = np.zeros_like(raw, dtype=bool)

    for region in regionprops(lab):
        minr, minc, maxr, maxc = region.bbox
        h = maxr - minr
        w = maxc - minc
        long_axis = max(h, w)
        short_axis = max(1, min(h, w))
        aspect = long_axis / short_axis

        if region.area < min_area_px:
            continue
        if long_axis < min_length_px:
            continue
        if short_axis > max_width_px:
            continue
        if aspect < min_aspect:
            continue

        out |= lab == region.label

    if dilate_px > 0 and out.any():
        out = dilation(out, disk(dilate_px))
    return out


def polygon_mask(shape: tuple, poly: Polygon, dilate_px: int = 0) -> np.ndarray:
    """Return a boolean mask of the polygon interior, clipped to ``shape``."""
    from skimage.draw import polygon as draw_polygon

    rr, cc = draw_polygon([v[0] for v in poly.vertices], [v[1] for v in poly.vertices], shape=shape)
    m = np.zeros(shape, dtype=bool)
    m[rr, cc] = True
    if dilate_px > 0 and m.any():
        m = dilation(m, disk(dilate_px))
    return m


def _min_area_rect_corners(points: np.ndarray) -> list[tuple[float, float]]:
    """Return the four (row, col) corners of the minimum-area bounding rectangle.

    ``points`` is an (N, 2) array of (row, col). Fewer than three points give
    the axis-aligned box.
    """
    from scipy.spatial import ConvexHull, QhullError

    if len(points) < 3:
        r0, c0 = points.min(axis=0)
        r1, c1 = points.max(axis=0)
        return [(r0, c0), (r0, c1), (r1, c1), (r1, c0)]
    try:
        hull = ConvexHull(points)
        hull_pts = points[hull.vertices]
    except QhullError:
        # Degenerate input (e.g. collinear points): search over the raw points
        # instead of failing.
        hull_pts = points
    n = len(hull_pts)
    min_area = float("inf")
    best: list[tuple[float, float]] = []
    for i in range(n):
        u = hull_pts[(i + 1) % n] - hull_pts[i]
        edge_len = float(np.linalg.norm(u))
        if edge_len < 1e-10:
            continue
        u = u / edge_len
        v = np.array([-u[1], u[0]])
        proj_u = hull_pts @ u
        proj_v = hull_pts @ v
        lo_u, hi_u = proj_u.min(), proj_u.max()
        lo_v, hi_v = proj_v.min(), proj_v.max()
        area = (hi_u - lo_u) * (hi_v - lo_v)
        if area < min_area:
            min_area = area
            corners = np.array(
                [
                    lo_u * u + lo_v * v,
                    hi_u * u + lo_v * v,
                    hi_u * u + hi_v * v,
                    lo_u * u + hi_v * v,
                ]
            )
            best = [(float(c[0]), float(c[1])) for c in corners]
    return best


def find_oriented_polygon(mask: np.ndarray, edge_margin: int = 20) -> Polygon | None:
    """Return the minimum-area rectangle around the largest interior mask region.

    Regions within ``edge_margin`` px of the image border are ignored. Returns
    ``None`` when no region qualifies.
    """
    from skimage.measure import find_contours, label, regionprops

    lab = label(mask.astype(np.uint8))
    h, w = mask.shape
    biggest = None
    best_area = 0
    for r in regionprops(lab):
        r0, c0, r1, c1 = r.bbox
        if r0 < edge_margin or c0 < edge_margin or r1 > h - edge_margin or c1 > w - edge_margin:
            continue
        if r.area > best_area:
            best_area = r.area
            biggest = r
    if biggest is None:
        return None
    blob = (lab == biggest.label).astype(np.uint8)
    contours = find_contours(blob, 0.5)
    if not contours:
        return None
    big_contour = max(contours, key=len)
    verts = _min_area_rect_corners(big_contour)
    return Polygon(verts)


def find_largest_interior_blob(
    mask: np.ndarray, edge_margin: int = 20, cluster_dilate_px: int = 6
) -> Box | None:
    """Return the box of the largest mask region away from the image edges.

    Regions within ``edge_margin`` px of the border, such as occluders entering
    from outside the frame, are ignored. The mask is first dilated by
    ``cluster_dilate_px`` to join nearby fragments, and the returned box is
    shrunk by the same amount.
    """
    from skimage.morphology import dilation

    work = dilation(mask, disk(cluster_dilate_px)) if mask.any() else mask
    from skimage.measure import label, regionprops

    lab = label(work.astype(np.uint8))
    h, w = mask.shape
    candidates = []
    for r in regionprops(lab):
        r0, c0, r1, c1 = r.bbox
        if r0 < edge_margin or c0 < edge_margin or r1 > h - edge_margin or c1 > w - edge_margin:
            continue
        candidates.append(r)
    if not candidates:
        return None
    biggest = max(candidates, key=lambda r: r.area)
    r0, c0, r1, c1 = biggest.bbox
    pad = cluster_dilate_px
    return Box(
        int(r0 + pad), int(c0 + pad), int(max(1, r1 - r0 - 2 * pad)), int(max(1, c1 - c0 - 2 * pad))
    )
