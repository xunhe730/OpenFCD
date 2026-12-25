"""Visualization defaults and color limits per scene type."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from openfcd.core.eta_view import compute_eta_color_range


def _limit(value) -> float | None:
    """Return a color limit as a float, or ``None`` if it is unset or not a number."""
    try:
        limit = float(value)
    except (TypeError, ValueError):
        return None
    return limit if np.isfinite(limit) else None


def map_limits(
    data: np.ndarray, viz_params: dict, *, zero_based: bool = False
) -> tuple[float, float]:
    """Return the color limits for a map of ``data``.

    ``viz_params["vmin"]`` and ``["vmax"]`` are used where they are set. Otherwise
    ``vmax`` is the 98th percentile of the absolute values, and ``vmin`` is zero if
    ``zero_based``, else ``-vmax``. Limits that are not increasing are ignored.
    """
    auto_vmin = 0.0 if zero_based else None
    vmin = _limit(viz_params.get("vmin"))
    viz = SimpleNamespace(
        eta_vmin_mm=auto_vmin if vmin is None else vmin,
        eta_vmax_mm=_limit(viz_params.get("vmax")),
    )
    limits = compute_eta_color_range(data, viz)
    if limits[0] < limits[1]:
        return limits
    return compute_eta_color_range(data, SimpleNamespace(eta_vmin_mm=auto_vmin, eta_vmax_mm=None))


def eta_map_defaults(eta: np.ndarray | None = None) -> dict:
    """Return η map defaults, with limits in mm if ``eta`` is given.

    The limits follow the renderers: percentile-based and symmetric about zero,
    even when the sampled frame is mostly one-sided.
    """
    params: dict = {
        "cmap": "RdBu_r",
        "vmin": None,
        "vmax": None,
        "colorbar": "right",
        "dpi": 150,
    }
    if eta is not None and eta.size > 0:
        viz = SimpleNamespace(eta_vmin_mm=None, eta_vmax_mm=None)
        vmin, vmax = compute_eta_color_range(np.asarray(eta, dtype=np.float64), viz, cmap="RdBu_r")
        params["vmin"] = vmin
        params["vmax"] = vmax
    return params


def rms_defaults(rms: np.ndarray | None = None) -> dict:
    """Return RMS map defaults; ``vmax`` is the 98th percentile of ``rms`` if given."""
    params: dict = {
        "cmap": "magma",
        "vmin": 0.0,
        "vmax": None,
        "colorbar": "right",
        "dpi": 150,
    }
    if rms is not None and rms.size > 0:
        valid = rms[~np.isnan(rms)]
        if valid.size > 0:
            params["vmax"] = float(np.percentile(valid, 98))
    return params


def profile_defaults() -> dict:
    return {
        "cmap": "RdBu_r",
        "vmin": None,
        "vmax": None,
        "colorbar": "bottom",
        "line_color": "red",
        "profile_color": "blue",
        "grid": True,
        "xlabel": "x (mm)",
        "ylabel": "Wave height η (mm)",
        "strip_mm": 2.0,
        "y_range_mm": 30.0,
        "min_roi_width_mm": 160.0,
        "min_roi_height_mm": 50.0,
        "x_padding_mm": 5.0,
        "auto_crop": True,
        "x_range_mm": None,
        "title": None,
        "dpi": 150,
    }


def scene_defaults(scene_type: str, data: np.ndarray | None = None) -> dict:
    """Return the default visualization parameters for ``scene_type``."""
    if scene_type == "eta_map":
        return eta_map_defaults(data)
    if scene_type == "rms":
        return rms_defaults(data)
    if scene_type == "profile":
        return profile_defaults()
    return {"dpi": 150}
