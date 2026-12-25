"""Wave statistics of segments along a profile line.

The line is sampled at about 1 px spacing with bilinear interpolation. The arc
length ``s_mm`` is zero at the line midpoint, matching the x axis of the profile
figure. Each segment ``[s_lo_mm, s_hi_mm]`` is analyzed independently with a
prominence-gated peak finder whose minimum peak distance follows from the
dominant FFT wavelength.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks

# Surface tension of clean water at about 25°C (N/m), density (kg/m³) and
# standard gravity (m/s²). The statistics assume a water free surface.
SURFACE_TENSION_WATER_N_PER_M: float = 0.072
WATER_DENSITY_KG_PER_M3: float = 997.0
GRAVITY_M_PER_S2: float = 9.80665


@dataclass(frozen=True)
class SegmentWaveStats:
    """Wave statistics of one segment on one frame.

    Positions, wavelengths and eta values are in mm; the radiation stresses
    assume eta in mm. Undefined quantities are NaN. ``wavenumber_per_mm`` is
    1/λ, not the angular wavenumber.
    """

    segment_idx: int  # 0-based position in the segment list
    s_lo_mm: float
    s_hi_mm: float
    peaks_s_mm: np.ndarray
    peaks_eta: np.ndarray
    troughs_s_mm: np.ndarray
    troughs_eta: np.ndarray
    peak_to_trough_heights: np.ndarray
    wavelength_mm: float
    wavenumber_per_mm: float
    n_peaks: int
    n_troughs: int
    lambda0_fft_mm: float
    S_gamma_N_per_m: float  # capillary: (3/4)·γ·k²·a²
    S_g_N_per_m: float  # gravity: (1/4)·ρ·g·a²
    S_cg_N_per_m: float  # total: S_gamma + S_g


@dataclass(frozen=True)
class FrameWaveStats:
    """Wave statistics of all analyzed segments of one frame."""

    segments: list[SegmentWaveStats]


def _empty_segment_stats(segment_idx: int, s_lo: float, s_hi: float) -> SegmentWaveStats:
    empty = np.empty(0, dtype=np.float64)
    return SegmentWaveStats(
        segment_idx=segment_idx,
        s_lo_mm=float(s_lo),
        s_hi_mm=float(s_hi),
        peaks_s_mm=empty,
        peaks_eta=empty,
        troughs_s_mm=empty,
        troughs_eta=empty,
        peak_to_trough_heights=empty,
        wavelength_mm=float("nan"),
        wavenumber_per_mm=float("nan"),
        n_peaks=0,
        n_troughs=0,
        lambda0_fft_mm=float("nan"),
        S_gamma_N_per_m=float("nan"),
        S_g_N_per_m=float("nan"),
        S_cg_N_per_m=float("nan"),
    )


def _estimate_lambda0_fft(eta_window: np.ndarray, ds_mm: float) -> float:
    """Estimate the dominant wavelength in mm from the peak of the FFT spectrum.

    Non-finite samples are set to zero. Returns NaN if the window has fewer than
    8 finite samples.
    """
    valid = np.isfinite(eta_window)
    if valid.sum() < 8:
        return float("nan")
    n = len(eta_window)
    y = eta_window.copy()
    y[~valid] = 0.0
    y -= float(np.nanmean(y))
    y *= np.hanning(n)
    fft_vals = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(n, d=ds_mm)
    if len(freqs) < 2:
        return float("nan")
    fft_vals[0] = 0.0
    peak_idx = int(np.argmax(fft_vals))
    f_peak = freqs[peak_idx]
    if f_peak <= 0.0:
        return float("nan")
    return float(1.0 / f_peak)


def _compute_heights(
    peaks_s: np.ndarray,
    peaks_eta: np.ndarray,
    troughs_s: np.ndarray,
    troughs_eta: np.ndarray,
) -> np.ndarray:
    """Adjacent peak-trough height magnitudes |eta_peak - eta_trough|."""
    if len(peaks_s) == 0 or len(troughs_s) == 0:
        return np.empty(0, dtype=np.float64)

    kinds: list[str] = (["peak"] * len(peaks_s)) + (["trough"] * len(troughs_s))
    s_all = np.concatenate([peaks_s, troughs_s])
    eta_all = np.concatenate([peaks_eta, troughs_eta])
    order = np.argsort(s_all, kind="stable")
    s_all = s_all[order]
    eta_all = eta_all[order]
    kinds = [kinds[i] for i in order]

    heights: list[float] = []
    for i in range(len(kinds) - 1):
        if kinds[i] != kinds[i + 1]:
            heights.append(abs(float(eta_all[i]) - float(eta_all[i + 1])))

    return np.array(heights, dtype=np.float64)


def _compute_one_segment(
    segment_idx: int,
    eta_profile: np.ndarray,
    s_profile_mm: np.ndarray,
    s_lo: float,
    s_hi: float,
    ds_mm: float,
    prominence_k: float,
) -> SegmentWaveStats:
    """Compute wave statistics for the slice ``s_lo <= s <= s_hi``."""
    s_lo_eff = max(float(s_lo), float(s_profile_mm[0]))
    s_hi_eff = min(float(s_hi), float(s_profile_mm[-1]))

    if s_hi_eff <= s_lo_eff:
        return _empty_segment_stats(segment_idx, s_lo, s_hi)

    mask = (s_profile_mm >= s_lo_eff) & (s_profile_mm <= s_hi_eff)
    eta_window = eta_profile[mask]
    s_window = s_profile_mm[mask]

    if len(eta_window) == 0:
        return _empty_segment_stats(segment_idx, s_lo, s_hi)

    lambda0 = _estimate_lambda0_fft(eta_window, ds_mm)

    n_pts = len(eta_window)
    if np.isfinite(lambda0) and lambda0 > 0.0:
        distance = max(2, int(0.5 * lambda0 / ds_mm))
    else:
        distance = max(2, int(0.05 * n_pts))

    sigma = float(np.nanstd(eta_window))
    prominence = prominence_k * sigma

    eta_clean = np.where(np.isfinite(eta_window), eta_window, 0.0)

    peaks_idx, _ = find_peaks(eta_clean, distance=distance, prominence=prominence)
    troughs_idx, _ = find_peaks(-eta_clean, distance=distance, prominence=prominence)

    peaks_s_mm = s_window[peaks_idx] if len(peaks_idx) else np.empty(0, dtype=np.float64)
    peaks_eta = eta_clean[peaks_idx] if len(peaks_idx) else np.empty(0, dtype=np.float64)
    troughs_s_mm = s_window[troughs_idx] if len(troughs_idx) else np.empty(0, dtype=np.float64)
    troughs_eta = eta_clean[troughs_idx] if len(troughs_idx) else np.empty(0, dtype=np.float64)

    n_peaks = int(len(peaks_idx))
    n_troughs = int(len(troughs_idx))

    lambda_parts: list[float] = []
    if n_peaks >= 2:
        lambda_parts.append(float(np.mean(np.diff(peaks_s_mm))))
    if n_troughs >= 2:
        lambda_parts.append(float(np.mean(np.diff(troughs_s_mm))))

    if lambda_parts:
        wavelength_mm = float(np.mean(lambda_parts))
        wavenumber_per_mm = (1.0 / wavelength_mm) if wavelength_mm != 0.0 else float("nan")
    else:
        wavelength_mm = float("nan")
        wavenumber_per_mm = float("nan")

    heights = _compute_heights(peaks_s_mm, peaks_eta, troughs_s_mm, troughs_eta)

    # Capillary-gravity radiation stress for small-amplitude deep-water waves:
    #   S_γ = (3/4)·γ·k²·a²,  S_g = (1/4)·ρ·g·a²,  S_cg = S_γ + S_g
    # with angular wavenumber k = 2π/λ (rad/mm). S is quadratic in amplitude, so
    # a² is the segment mean of (H/2)², not the square of the largest amplitude.
    # Length units cancel in a²·k²; S_g needs a² in m².
    if heights.size > 0 and np.isfinite(wavenumber_per_mm):
        a_sq_mm2 = 0.25 * float(np.mean(heights * heights))
        a_sq_m2 = a_sq_mm2 * 1e-6
        k_phys = 2.0 * np.pi * float(wavenumber_per_mm)
        S_gamma = 0.75 * SURFACE_TENSION_WATER_N_PER_M * a_sq_mm2 * (k_phys * k_phys)
        S_g = 0.25 * WATER_DENSITY_KG_PER_M3 * GRAVITY_M_PER_S2 * a_sq_m2
        S_cg = S_gamma + S_g
    else:
        S_gamma = float("nan")
        S_g = float("nan")
        S_cg = float("nan")

    return SegmentWaveStats(
        segment_idx=segment_idx,
        s_lo_mm=float(s_lo),
        s_hi_mm=float(s_hi),
        peaks_s_mm=peaks_s_mm,
        peaks_eta=peaks_eta,
        troughs_s_mm=troughs_s_mm,
        troughs_eta=troughs_eta,
        peak_to_trough_heights=heights,
        wavelength_mm=wavelength_mm,
        wavenumber_per_mm=wavenumber_per_mm,
        n_peaks=n_peaks,
        n_troughs=n_troughs,
        lambda0_fft_mm=lambda0,
        S_gamma_N_per_m=S_gamma,
        S_g_N_per_m=S_g,
        S_cg_N_per_m=S_cg,
    )


def compute_frame_wave_stats(
    eta: np.ndarray,
    profile_line: tuple[tuple[float, float], tuple[float, float]],
    px_per_mm: float,
    segments: list[tuple[float, float]],
    prominence_k: float = 0.3,
) -> FrameWaveStats:
    """Compute wave statistics for segments of a profile line.

    Parameters
    ----------
    eta : (H, W) eta field of one frame, in mm.
    profile_line : ((r0, c0), (r1, c1)) pixel-coordinate endpoints.
    px_per_mm : pixels per mm (scalar, > 0).
    segments : list of (s_lo_mm, s_hi_mm) tuples for each segment to analyze.
    prominence_k : minimum peak prominence, as a fraction of the standard
        deviation of eta in the segment.

    Returns
    -------
    FrameWaveStats with one ``SegmentWaveStats`` entry per input segment, in
    the same order as ``segments``.
    """
    (r0, c0), (r1, c1) = profile_line
    dr = float(r1) - float(r0)
    dc = float(c1) - float(c0)
    L_px = float(np.hypot(dr, dc))

    if not segments:
        return FrameWaveStats(segments=[])

    if L_px == 0.0 or px_per_mm <= 0.0:
        return FrameWaveStats(
            segments=[
                _empty_segment_stats(idx, s_lo, s_hi) for idx, (s_lo, s_hi) in enumerate(segments)
            ]
        )

    ds_px = 1.0
    n_samples = max(2, int(L_px / ds_px) + 1)
    t_vals = np.linspace(0.0, 1.0, n_samples)
    rows = float(r0) + t_vals * dr
    cols = float(c0) + t_vals * dc

    eta_profile = map_coordinates(
        np.asarray(eta, dtype=np.float64),
        [rows, cols],
        order=1,
        mode="constant",
        cval=float("nan"),
    )

    ds_mm = 1.0 / px_per_mm
    L_mm = L_px * ds_mm
    s_profile_mm = t_vals * L_mm - 0.5 * L_mm

    out: list[SegmentWaveStats] = []
    for idx, (s_lo, s_hi) in enumerate(segments):
        out.append(
            _compute_one_segment(
                segment_idx=idx,
                eta_profile=eta_profile,
                s_profile_mm=s_profile_mm,
                s_lo=float(s_lo),
                s_hi=float(s_hi),
                ds_mm=ds_mm,
                prominence_k=prominence_k,
            )
        )

    return FrameWaveStats(segments=out)
