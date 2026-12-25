"""Qt-free helpers for computing wave statistics during live preview.

They accept the loosely typed inputs the GUI holds and also run headless.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from openfcd.core.profile.calibration import SpatialCalibration


def resolve_px_per_mm(
    calibration: SpatialCalibration | None,
    viz_params_fallback: Any | None = None,
) -> float | None:
    """Return a positive ``px_per_mm``, or ``None`` if neither source has one.

    ``calibration.pixel_per_mm`` takes precedence over
    ``viz_params_fallback["px_per_mm"]``.
    """
    if calibration is not None:
        px = getattr(calibration, "pixel_per_mm", None)
        try:
            if px is not None and float(px) > 0:
                return float(px)
        except (TypeError, ValueError):
            pass
    if isinstance(viz_params_fallback, dict):
        val = viz_params_fallback.get("px_per_mm")
        try:
            if val is not None and float(val) > 0:
                return float(val)
        except (TypeError, ValueError):
            pass
    return None


def compute_live_stats(
    *,
    eta: np.ndarray | None,
    profile_line: tuple[tuple[float, float], tuple[float, float]] | None,
    segments: Iterable[tuple[float, float]],
    prominence_k: float,
    px_per_mm: float,
):
    """Compute wave statistics for the live preview.

    Returns ``None`` if a required input is missing or the computation raises,
    because invalid intermediate GUI state must not crash the preview.
    """
    if eta is None or profile_line is None:
        return None
    seg_list = [(float(lo), float(hi)) for lo, hi in segments]
    if not seg_list:
        return None
    try:
        from openfcd.core.wave_stats import compute_frame_wave_stats

        return compute_frame_wave_stats(
            eta=np.asarray(eta, dtype=np.float64),
            profile_line=profile_line,
            px_per_mm=float(px_per_mm or 1.0),
            segments=seg_list,
            prominence_k=float(prominence_k),
        )
    except Exception:
        return None
