"""Line-aligned region extraction and 1-D profile sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from openfcd.core.profile.calibration import parse_profile_x_range

__all__ = [
    "ProfileLineLike",
    "ProfileWindow",
    "extract_profile_window",
]


ProfileLineLike = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class ProfileWindow:
    """Line-aligned region of an eta field and its profile.

    ``eta`` has shape (len(y_mm), len(x_mm)); x runs along the line and y
    normal to it, both with their origin at the line midpoint. Positive y is to
    the left of the line direction, as seen in the image. ``profile_mm``
    holds the eta values along ``x_mm``.
    """

    eta: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    profile_mm: np.ndarray


def _line_points(profile_line: Any) -> ProfileLineLike | None:
    if profile_line is None:
        return None
    try:
        if hasattr(profile_line, "p0") and hasattr(profile_line, "p1"):
            p0 = profile_line.p0
            p1 = profile_line.p1
        else:
            p0, p1 = profile_line
        return (
            (float(p0[0]), float(p0[1])),
            (float(p1[0]), float(p1[1])),
        )
    except (TypeError, ValueError, IndexError):
        return None


def _line_basis(line: ProfileLineLike) -> tuple[float, float, float, float, float, float, float]:
    """Return the line frame in (row, col) pixels.

    The tuple is (center_r, center_c, unit_r, unit_c, normal_r, normal_c, length).
    """
    (r0, c0), (r1, c1) = line
    dr = r1 - r0
    dc = c1 - c0
    length_px = float(np.hypot(dr, dc))
    if length_px <= 0:
        raise ValueError("profile_line has zero length")
    center_r = 0.5 * (r0 + r1)
    center_c = 0.5 * (c0 + c1)
    unit_r = dr / length_px
    unit_c = dc / length_px
    return center_r, center_c, unit_r, unit_c, -unit_c, unit_r, length_px


def _sample_nearest(eta: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    h, w = eta.shape
    values = np.full(rows.shape, np.nan, dtype=float)
    valid = (rows >= 0) & (rows <= h - 1) & (cols >= 0) & (cols <= w - 1)
    if np.any(valid):
        rr = np.rint(rows[valid]).astype(int)
        cc = np.rint(cols[valid]).astype(int)
        values[valid] = eta[rr, cc].astype(float)
    return values


def _nanmean_no_warning(values: np.ndarray, axis: int) -> np.ndarray:
    finite = np.isfinite(values)
    counts = finite.sum(axis=axis)
    sums = np.where(finite, values, 0.0).sum(axis=axis)
    out = np.full(sums.shape, np.nan, dtype=float)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def extract_profile_window(
    eta: np.ndarray,
    profile_line: Any,
    *,
    px_per_mm: float = 1.0,
    strip_mm: float = 2.0,
    y_range_mm: float = 50.0,
    x_range_mm: Any = None,
    x_padding_mm: float = 5.0,
    min_roi_width_mm: float = 160.0,
    min_roi_height_mm: float = 50.0,
    auto_crop: bool = True,
) -> ProfileWindow:
    """Extract the line-aligned region around a profile line.

    The region is centered on the line midpoint and is NaN outside the image. It
    covers at least the padded line, the y range and the minimum sizes, and is
    extended in x to cover the requested x range. ``auto_crop`` trims outer rows
    and columns with many invalid samples. The profile is the mean over
    ``|y| <= strip_mm / 2``.
    """
    eta = np.asarray(eta, dtype=float)
    if eta.ndim != 2 or eta.size == 0:
        raise ValueError("eta must be a non-empty 2-D array")
    line = _line_points(profile_line)
    if line is None:
        raise ValueError("profile_line is required")

    px_per_mm = max(float(px_per_mm or 1.0), 1e-9)
    center_r, center_c, unit_r, unit_c, normal_r, normal_c, length_px = _line_basis(line)
    length_mm = length_px / px_per_mm
    width_mm = max(
        length_mm + 2.0 * max(0.0, float(x_padding_mm or 0.0)),
        max(1.0, float(min_roi_width_mm or 160.0)),
    )
    height_mm = max(
        max(1.0, float(y_range_mm or 50.0)),
        max(1.0, float(min_roi_height_mm or 50.0)),
    )
    x_lo, x_hi = -width_mm / 2.0, width_mm / 2.0
    requested_x_range = parse_profile_x_range(x_range_mm)
    if requested_x_range is not None:
        reach_mm = float(np.hypot(*eta.shape)) / px_per_mm  # no image data lies beyond
        x_lo = min(x_lo, max(requested_x_range[0], -reach_mm))
        x_hi = max(x_hi, min(requested_x_range[1], reach_mm))
    x_mm = np.linspace(x_lo, x_hi, max(3, int(round((x_hi - x_lo) * px_per_mm)) + 1))
    y_mm = np.linspace(
        -height_mm / 2.0, height_mm / 2.0, max(3, int(round(height_mm * px_per_mm)) + 1)
    )

    rows = center_r + x_mm[None, :] * px_per_mm * unit_r + y_mm[:, None] * px_per_mm * normal_r
    cols = center_c + x_mm[None, :] * px_per_mm * unit_c + y_mm[:, None] * px_per_mm * normal_c
    window = _sample_nearest(eta, rows, cols)

    if auto_crop and window.size:
        n_chk = max(2, window.shape[0] // 8)
        col_ok = (np.mean(np.isfinite(window[:n_chk, :]), axis=0) > 0.90) & (
            np.mean(np.isfinite(window[-n_chk:, :]), axis=0) > 0.90
        )
        valid_cols = np.where(col_ok)[0]
        if len(valid_cols) >= 3:
            lo, hi = int(valid_cols[0]), int(valid_cols[-1]) + 1
            window = window[:, lo:hi]
            x_mm = x_mm[lo:hi]
        row_ok = np.mean(np.isfinite(window), axis=1) > 0.5
        valid_rows = np.where(row_ok)[0]
        if len(valid_rows) >= 3:
            lo, hi = int(valid_rows[0]), int(valid_rows[-1]) + 1
            window = window[lo:hi, :]
            y_mm = y_mm[lo:hi]

    strip_half = max(0.0, float(strip_mm or 0.0) / 2.0)
    if strip_half <= 0:
        center_idx = int(np.argmin(np.abs(y_mm)))
        profile = window[center_idx, :].astype(float)
    else:
        strip_mask = np.abs(y_mm) <= strip_half
        if not np.any(strip_mask):
            strip_mask = np.abs(y_mm) == np.min(np.abs(y_mm))
        profile = _nanmean_no_warning(window[strip_mask, :], axis=0)
    return ProfileWindow(eta=window, x_mm=x_mm, y_mm=y_mm, profile_mm=profile)


def _crop_window(
    window: ProfileWindow,
    display_x_range: tuple[float, float] | None,
    display_y_range_mm: float | None,
) -> ProfileWindow:
    x_mask = np.ones(window.x_mm.shape, dtype=bool)
    y_mask = np.ones(window.y_mm.shape, dtype=bool)
    if display_x_range is not None:
        xmin, xmax = display_x_range
        x_mask = (window.x_mm >= xmin) & (window.x_mm <= xmax)
    if display_y_range_mm is not None and display_y_range_mm > 0:
        half = display_y_range_mm / 2.0
        proposed = (window.y_mm >= -half) & (window.y_mm <= half)
        if np.count_nonzero(proposed) >= 2:
            y_mask = proposed
    return ProfileWindow(
        eta=window.eta[np.ix_(y_mask, x_mask)],
        x_mm=window.x_mm[x_mask],
        y_mm=window.y_mm[y_mask],
        profile_mm=window.profile_mm[x_mask],
    )
