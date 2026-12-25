"""Array operations for reconstructing and cleaning a surface height field."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter
from skimage.color import rgb2gray
from skimage.io import imread

from openfcd.core.types import Carrier


def cosine_taper(shape: tuple, alpha: float = 0.08) -> np.ndarray:
    """Return a 2D Tukey window that tapers the fraction ``alpha`` of each axis."""
    from scipy.signal import windows

    wy = windows.tukey(shape[0], alpha=alpha)
    wx = windows.tukey(shape[1], alpha=alpha)
    return np.outer(wy, wx)


def edge_margin_mask(shape: tuple, margin_px: int) -> np.ndarray:
    """Return a mask that is True within ``margin_px`` of any edge."""
    m = np.zeros(shape, dtype=bool)
    if margin_px <= 0:
        return m
    m[:margin_px, :] = True
    m[-margin_px:, :] = True
    m[:, :margin_px] = True
    m[:, -margin_px:] = True
    return m


def detrend_plane(eta: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    """Subtract a least-squares linear plane fitted over ``valid`` pixels.

    Returns the detrended field and the slope (x, y) of the plane per pixel.

    A small rigid translation between the reference and deformed images biases
    the displacement uniformly, which gradient integration turns into a large
    ramp.
    """
    h, w = eta.shape
    yy, xx = np.mgrid[0:h, 0:w]
    A = np.column_stack([xx[valid].ravel(), yy[valid].ravel(), np.ones(int(valid.sum()))])
    b = eta[valid].ravel()
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    plane = coef[0] * xx + coef[1] * yy + coef[2]
    return eta - plane, (float(coef[0]), float(coef[1]))


def suppress_nonphysical_eta_filaments(
    eta: np.ndarray,
    *,
    low_signal_mask: np.ndarray | None = None,
    residual_percentile: float = 98.5,
    median_window_px: int = 11,
    min_length_px: int = 10,
    max_width_px: int = 6,
    min_aspect: float = 4.0,
    glint_max_area_px: int = 2500,
    glint_max_size_px: int = 96,
) -> np.ndarray:
    """Inpaint narrow jumps and compact dipoles in eta near low-signal regions.

    Wires, glints and small occluders corrupt the carriers locally and leak
    through the gradient integration. Line-like jumps are also repaired at the
    image edge, or anywhere if ``low_signal_mask`` is empty or None.
    """
    from skimage.draw import line
    from skimage.measure import label, regionprops
    from skimage.morphology import dilation, disk
    from skimage.restoration import inpaint_biharmonic
    from skimage.transform import probabilistic_hough_line

    work = np.asarray(eta, dtype=np.float64)
    finite = np.isfinite(work)
    if finite.sum() < 100:
        return work

    background = median_filter(np.where(finite, work, 0.0), size=median_window_px, mode="nearest")
    residual = np.abs(work - background)
    residual_valid = residual[finite]
    median_res = float(np.median(residual_valid))
    mad_res = float(np.median(np.abs(residual_valid - median_res))) + 1e-12
    percentile_thr = float(np.percentile(residual_valid, residual_percentile))
    robust_thr = median_res + 6.0 * mad_res
    threshold = max(percentile_thr, robust_thr)
    seed = residual > threshold

    anchor_region = None
    if low_signal_mask is not None and low_signal_mask.any():
        anchor_region = dilation(low_signal_mask, disk(16))

    line_mask = np.zeros_like(seed, dtype=bool)
    # A fixed seed keeps the output deterministic across calls and threads.
    for p0, p1 in probabilistic_hough_line(
        seed,
        threshold=10,
        line_length=min_length_px,
        line_gap=6,
        rng=np.random.default_rng(0),
    ):
        rr, cc = line(p0[1], p0[0], p1[1], p1[0])
        segment = np.zeros_like(seed, dtype=bool)
        segment[rr, cc] = True
        segment = dilation(segment, disk(2))
        touches_edge = (
            rr.min() <= 4
            or cc.min() <= 4
            or rr.max() >= work.shape[0] - 4
            or cc.max() >= work.shape[1] - 4
        )
        anchored = anchor_region is None or np.any(segment & anchor_region) or touches_edge
        if anchored:
            line_mask |= segment

    lab = label(seed.astype(np.uint8))
    candidate = np.zeros_like(seed, dtype=bool)
    for region in regionprops(lab):
        minr, minc, maxr, maxc = region.bbox
        h = maxr - minr
        w = maxc - minc
        long_axis = max(h, w)
        short_axis = max(1, min(h, w))
        aspect = long_axis / short_axis
        if long_axis < min_length_px:
            continue
        if short_axis > max_width_px:
            continue
        if aspect < min_aspect:
            continue
        region_mask = lab == region.label
        touches_edge = (
            minr <= 4 or minc <= 4 or maxr >= work.shape[0] - 4 or maxc >= work.shape[1] - 4
        )
        anchored = anchor_region is None or np.any(region_mask & anchor_region) or touches_edge
        if not anchored:
            continue
        candidate |= region_mask

    if anchor_region is not None:
        # Reflective pinholes produce compact dipoles rather than lines. Only
        # small components near an anchor are repaired, so wave bands away from
        # glints are left alone.
        glint_lab = label((seed & anchor_region).astype(np.uint8))
        for region in regionprops(glint_lab):
            minr, minc, maxr, maxc = region.bbox
            h = maxr - minr
            w = maxc - minc
            if region.area > glint_max_area_px:
                continue
            if max(h, w) > glint_max_size_px:
                continue
            candidate |= glint_lab == region.label

    candidate |= line_mask
    candidate &= finite
    if not candidate.any():
        return work

    candidate = dilation(candidate, disk(1))

    fill_value = float(np.nanmedian(work[finite]))
    filled = np.where(finite, work, fill_value)
    out = work.copy()
    repair_lab = label(candidate.astype(np.uint8))
    pad = max(8, median_window_px * 2)
    for region in regionprops(repair_lab):
        minr, minc, maxr, maxc = region.bbox
        r0 = max(0, minr - pad)
        c0 = max(0, minc - pad)
        r1 = min(work.shape[0], maxr + pad)
        c1 = min(work.shape[1], maxc + pad)
        target_crop = repair_lab[r0:r1, c0:c1] == region.label
        finite_crop = finite[r0:r1, c0:c1]
        mask_crop = target_crop | ~finite_crop
        crop = filled[r0:r1, c0:c1]
        repaired = inpaint_biharmonic(crop, mask_crop, channel_axis=None)
        out_crop = out[r0:r1, c0:c1]
        out_crop[target_crop] = repaired[target_crop]
        out[r0:r1, c0:c1] = out_crop
    return out


def carrier_phase_residual(
    img: np.ndarray,
    carriers: Sequence[Carrier],
    *,
    window_px: int = 11,
) -> np.ndarray:
    """Return the largest absolute deviation (rad) of a carrier phase from its local mean.

    Large values flag phase jumps from glints, saturation and occluder edges.
    """
    from openfcd.core.fcd import fcd_phases

    size = max(3, int(window_px))
    if size % 2 == 0:
        size += 1
    residual = np.zeros(np.asarray(img).shape, dtype=np.float64)
    for phi in fcd_phases(img, list(carriers), unwrap=False):
        c = uniform_filter(np.cos(phi), size=size, mode="nearest")
        s = uniform_filter(np.sin(phi), size=size, mode="nearest")
        local = np.arctan2(s, c)
        delta = np.angle(np.exp(1j * (phi - local)))
        residual = np.maximum(residual, np.abs(delta))
    return residual


def _robust_high_threshold(values: np.ndarray, percentile: float, sigma: float) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("inf")
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) + 1e-12
    return max(float(np.percentile(finite, percentile)), med + sigma * mad)


def eta_confidence_mask(
    eta: np.ndarray,
    *,
    carrier_amplitude_map: np.ndarray | None = None,
    phase_residual: np.ndarray | None = None,
    anchor_mask: np.ndarray | None = None,
    occlusion_mask: np.ndarray | None = None,
    median_window_px: int = 11,
    residual_percentile: float = 98.5,
    phase_percentile: float = 97.5,
    carrier_low_ratio: float = 0.55,
    anchor_dilate_px: int = 18,
    occlusion_boundary_px: int = 28,
    max_component_area_px: int = 6000,
    max_component_size_px: int = 180,
    return_debug: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a mask of finite eta pixels corrupted by unreliable carriers.

    Broad wave structure away from any anchor is not marked. With
    ``return_debug`` also return the intermediate maps.
    """
    from skimage.measure import label, regionprops
    from skimage.morphology import dilation, disk

    work = np.asarray(eta, dtype=np.float64)
    finite = np.isfinite(work)
    empty = np.zeros(work.shape, dtype=bool)
    if finite.sum() < 100:
        if return_debug:
            return empty, {
                "eta_residual": np.zeros(work.shape, dtype=np.float64),
                "eta_seed": empty,
                "carrier_bad": empty,
                "phase_bad": empty,
                "anchor": empty,
            }
        return empty

    size = max(3, int(median_window_px))
    if size % 2 == 0:
        size += 1
    fill_value = float(np.nanmedian(work[finite]))
    filled = np.where(finite, work, fill_value)
    local = median_filter(filled, size=size, mode="nearest")
    eta_residual = np.abs(work - local)
    eta_residual[~finite] = 0.0
    residual_valid = eta_residual[finite]
    hard_thr = _robust_high_threshold(residual_valid, residual_percentile, 6.0)
    soft_thr = _robust_high_threshold(residual_valid, 95.0, 4.0)
    eta_seed = eta_residual > hard_thr
    eta_seed_soft = eta_residual > soft_thr

    carrier_bad = empty.copy()
    if carrier_amplitude_map is not None and carrier_amplitude_map.shape == work.shape:
        amp = np.asarray(carrier_amplitude_map, dtype=np.float64)
        amp_pos = amp[np.isfinite(amp) & (amp > 0)]
        if amp_pos.size:
            amp_ref = float(np.median(amp_pos))
            carrier_bad = amp < carrier_low_ratio * amp_ref

    phase_bad = empty.copy()
    if phase_residual is not None and phase_residual.shape == work.shape:
        phase = np.asarray(phase_residual, dtype=np.float64)
        phase_values = phase[finite & np.isfinite(phase)]
        if phase_values.size:
            phase_thr = max(_robust_high_threshold(phase_values, phase_percentile, 4.0), 0.45)
            phase_bad = phase > phase_thr

    anchor = carrier_bad | phase_bad
    if anchor_mask is not None and anchor_mask.shape == work.shape:
        anchor |= np.asarray(anchor_mask, dtype=bool)
    anchor &= finite | carrier_bad | phase_bad

    if anchor.any():
        anchor_region = dilation(anchor, footprint=disk(max(1, int(anchor_dilate_px))))
    else:
        anchor_region = empty.copy()

    candidate = eta_seed & anchor_region & finite

    near_occlusion = empty.copy()
    if occlusion_mask is not None and occlusion_mask.shape == work.shape:
        occ = np.asarray(occlusion_mask, dtype=bool)
        if occ.any():
            near_occlusion = (
                dilation(occ, footprint=disk(max(1, int(occlusion_boundary_px)))) & ~occ
            )
            candidate |= eta_seed_soft & near_occlusion & finite

    if candidate.any():
        candidate = dilation(candidate, footprint=disk(1)) & finite

    accepted = empty.copy()
    lab = label(candidate.astype(np.uint8), connectivity=1)
    for region in regionprops(lab):
        minr, minc, maxr, maxc = region.bbox
        h = maxr - minr
        w = maxc - minc
        if region.area > max_component_area_px:
            continue
        if max(h, w) > max_component_size_px:
            continue
        accepted |= lab == region.label

    if return_debug:
        return accepted, {
            "eta_residual": eta_residual,
            "eta_seed": eta_seed,
            "eta_seed_soft": eta_seed_soft,
            "carrier_bad": carrier_bad,
            "phase_bad": phase_bad,
            "anchor": anchor_region,
            "near_occlusion": near_occlusion,
        }
    return accepted


def repair_eta_confidence_artifacts(
    eta: np.ndarray,
    artifact_mask: np.ndarray,
    *,
    pad_px: int = 24,
) -> np.ndarray:
    """Locally inpaint finite eta artifact pixels selected by a confidence mask."""
    from skimage.measure import label, regionprops
    from skimage.restoration import inpaint_biharmonic

    work = np.asarray(eta, dtype=np.float64)
    mask = np.asarray(artifact_mask, dtype=bool)
    finite = np.isfinite(work)
    mask &= finite
    if not mask.any() or finite.sum() < 100:
        return work.copy()

    fill_value = float(np.nanmedian(work[finite]))
    filled = np.where(finite, work, fill_value)
    out = work.copy()
    lab = label(mask.astype(np.uint8), connectivity=1)
    for region in regionprops(lab):
        minr, minc, maxr, maxc = region.bbox
        r0 = max(0, minr - pad_px)
        c0 = max(0, minc - pad_px)
        r1 = min(work.shape[0], maxr + pad_px)
        c1 = min(work.shape[1], maxc + pad_px)
        target_crop = lab[r0:r1, c0:c1] == region.label
        finite_crop = finite[r0:r1, c0:c1]
        mask_crop = target_crop | ~finite_crop
        crop = filled[r0:r1, c0:c1]
        repaired = inpaint_biharmonic(crop, mask_crop, channel_axis=None)
        out_crop = out[r0:r1, c0:c1]
        out_crop[target_crop] = repaired[target_crop]
        out[r0:r1, c0:c1] = out_crop
    return out


def fill_small_eta_holes(
    eta: np.ndarray,
    *,
    px_per_mm: float,
    radius_mm: float,
    max_aspect_ratio: float = 2.5,
    hard_max_radius_mm: float = 2.0,
) -> np.ndarray:
    """Fill small, compact NaN holes in eta, such as those left by glints.

    ``radius_mm`` is capped at ``hard_max_radius_mm``. Large occluders,
    elongated regions and regions touching the border stay NaN.
    """
    if radius_mm <= 0 or px_per_mm <= 0:
        return np.asarray(eta, dtype=np.float64)

    from scipy.ndimage import binary_dilation
    from skimage.measure import label, regionprops
    from skimage.restoration import inpaint_biharmonic

    work = np.asarray(eta, dtype=np.float64)
    finite = np.isfinite(work)
    if finite.sum() < 100:
        return work.copy()

    invalid = ~finite
    if not invalid.any():
        return work.copy()

    effective_radius_mm = min(float(radius_mm), float(hard_max_radius_mm))
    radius_px = max(1, int(round(effective_radius_mm * float(px_per_mm))))
    max_area = np.pi * float(radius_px**2)
    max_bbox = max(1, 2 * radius_px)
    pad = max(8, radius_px)
    out = work.copy()

    lab = label(invalid.astype(np.uint8), connectivity=1)
    h_img, w_img = work.shape
    for region in regionprops(lab):
        minr, minc, maxr, maxc = region.bbox
        if minr == 0 or minc == 0 or maxr == h_img or maxc == w_img:
            continue

        height = maxr - minr
        width = maxc - minc
        long_axis = max(height, width)
        short_axis = max(1, min(height, width))
        if region.area > max_area:
            continue
        if long_axis > max_bbox:
            continue
        if long_axis / short_axis > max_aspect_ratio:
            continue

        component = lab == region.label
        ring = binary_dilation(component, iterations=1) & ~component
        if not ring.any() or not np.all(finite[ring]):
            continue

        r0 = max(0, minr - pad)
        c0 = max(0, minc - pad)
        r1 = min(h_img, maxr + pad)
        c1 = min(w_img, maxc + pad)
        crop = out[r0:r1, c0:c1]
        crop_finite = np.isfinite(crop)
        if crop_finite.sum() < 16:
            continue

        fill_value = float(np.nanmedian(crop[crop_finite]))
        filled = np.where(crop_finite, crop, fill_value)
        mask_crop = component[r0:r1, c0:c1]
        repaired = inpaint_biharmonic(filled, mask_crop, channel_axis=None)
        crop_out = crop.copy()
        crop_out[mask_crop] = repaired[mask_crop]
        out[r0:r1, c0:c1] = crop_out

    return out


def poisson_residual_diagnostics(
    eta_mm: np.ndarray,
    measured_sx: np.ndarray,
    measured_sy: np.ndarray,
    *,
    px_per_mm: float,
    valid_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray | float]:
    """Compare the gradient of eta with the measured slopes (dimensionless).

    Return maps of the residual (x, y and magnitude) and of the slope curl in
    1/mm, and the residual RMS. Slopes without a valid height are excluded;
    otherwise occlusion boundaries would appear as curl errors.
    """
    eta = np.asarray(eta_mm, dtype=np.float64)
    sx = np.asarray(measured_sx, dtype=np.float64)
    sy = np.asarray(measured_sy, dtype=np.float64)
    if eta.shape != sx.shape or eta.shape != sy.shape:
        raise ValueError("eta_mm, measured_sx, and measured_sy must share shape")
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")

    valid = np.isfinite(eta) & np.isfinite(sx) & np.isfinite(sy)
    if valid_mask is not None:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != eta.shape:
            raise ValueError("valid_mask must share eta_mm shape")
        valid &= mask
    sx = np.where(valid, sx, np.nan)
    sy = np.where(valid, sy, np.nan)

    spacing_mm = 1.0 / float(px_per_mm)
    grad_y, grad_x = np.gradient(eta, spacing_mm, spacing_mm, edge_order=1)
    residual_x = grad_x - sx
    residual_y = grad_y - sy
    residual_mag = np.sqrt(residual_x**2 + residual_y**2)
    finite = np.isfinite(residual_mag) & valid
    residual_rms = (
        float(np.sqrt(np.nanmean(residual_mag[finite] ** 2))) if finite.any() else float("nan")
    )

    dsy_dx = np.gradient(sy, spacing_mm, axis=1, edge_order=1)
    dsx_dy = np.gradient(sx, spacing_mm, axis=0, edge_order=1)
    curl_inconsistency = dsy_dx - dsx_dy
    return {
        "poisson_residual_x": residual_x,
        "poisson_residual_y": residual_y,
        "poisson_residual": residual_mag,
        "curl_inconsistency": curl_inconsistency,
        "poisson_residual_rms": residual_rms,
    }


def load_gray(path: Path | str) -> np.ndarray:
    """Load an image as a float64 grayscale array.

    Color images are scaled to [0, 1]; grayscale images keep their stored range.
    An alpha channel is ignored.

    Raises:
        OSError: If the file is not a readable image. The message names the file.
    """
    try:
        img = imread(str(path))
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise OSError(f"Cannot read image {path}: {exc}") from exc
    if img.ndim == 3 and img.shape[2] in (2, 4):
        img = img[..., :-1].squeeze()
    if img.ndim == 3:
        img = rgb2gray(img)
    return img.astype(np.float64)


@dataclass
class GeomParams:
    """Optical geometry parameters needed for calibration."""

    pattern_period_mm: float  # checker cell side, not the black-white cycle
    alpha: float  # 1 - n_air / n, with n the index of the layer below the surface
    h_p_eff_mm: float  # effective pattern-to-surface distance (mm)
