"""Spatial calibration and visualization-parameter parsing for profile figures.

Loosely typed input from stored results, the GUI or the CLI is coerced to typed
values here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from matplotlib import colormaps

__all__ = [
    "SpatialCalibration",
    "ProfileVizParams",
    "resolve_spatial_calibration",
    "parse_profile_x_range",
    "format_profile_x_range",
]


def _float_or_none(value: Any) -> float | None:
    if value in (None, "", "auto"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _positive(value: Any, default: float) -> float:
    parsed = _float_or_none(value)
    return parsed if parsed is not None and parsed > 0 else default


def _nonnegative(value: Any, default: float) -> float:
    parsed = _float_or_none(value)
    return parsed if parsed is not None and parsed >= 0 else default


@dataclass(frozen=True)
class SpatialCalibration:
    """Image scale in px/mm and where it came from.

    ``degraded_reason`` is set when the value is not the one stored with the run.
    """

    pixel_per_mm: float
    source: str
    calibration: dict[str, Any]
    degraded_reason: str | None = None


def _calibration_from_mapping(data: dict[str, Any], source: str) -> SpatialCalibration | None:
    px = _float_or_none(data.get("pixel_per_mm") or data.get("pixel_per_mm_median"))
    if px is None or px <= 0:
        return None
    calibration = dict(data)
    calibration["pixel_per_mm"] = float(px)
    return SpatialCalibration(
        pixel_per_mm=float(px),
        source=str(calibration.get("spatial_calibration_source") or source),
        calibration=calibration,
    )


def _manifest_calibration(run_manifest: dict[str, Any] | None) -> SpatialCalibration | None:
    if not run_manifest:
        return None
    calibration = run_manifest.get("calibration")
    if isinstance(calibration, dict):
        return _calibration_from_mapping(calibration, "manifest")
    return _calibration_from_mapping(run_manifest, "manifest")


def _coerce_spatial_calibration(value: Any) -> SpatialCalibration | None:
    if isinstance(value, SpatialCalibration):
        return value
    if isinstance(value, dict):
        return _calibration_from_mapping(
            value, str(value.get("spatial_calibration_source") or "provided")
        )
    return None


def resolve_spatial_calibration(
    result_store: Any,
    batch: str,
    frame_idx: int | None,
    run_manifest: dict[str, Any] | None = None,
    project: Any | None = None,
) -> SpatialCalibration:
    """Resolve the spatial calibration of a run.

    Sources are tried in order: frame attributes, batch attributes, the run
    manifest, ``project.profile.px_per_mm``, and finally 1 px/mm. The last two
    are reported as ``fallback_unverified``.
    """
    if frame_idx is not None:
        try:
            attrs = result_store.read_frame_attrs(batch, int(frame_idx))
            found = _calibration_from_mapping(dict(attrs), "frame_attrs")
            if found is not None:
                return found
        except Exception:
            pass
    try:
        meta = result_store.read_batch_meta(batch)
        data = dict(meta)
        if data.get("calibration_json"):
            try:
                data.update(json.loads(str(data["calibration_json"])))
            except json.JSONDecodeError:
                pass
        found = _calibration_from_mapping(data, "batch_attrs")
        if found is not None:
            return found
    except Exception:
        pass
    found = _manifest_calibration(run_manifest)
    if found is not None:
        return found
    fallback = getattr(getattr(project, "profile", None), "px_per_mm", None)
    px = _float_or_none(fallback)
    if px is not None and px > 0:
        return SpatialCalibration(
            pixel_per_mm=float(px),
            source="fallback_unverified",
            calibration={
                "pixel_per_mm": float(px),
                "spatial_calibration_source": "fallback_unverified",
            },
            degraded_reason="Spatial calibration was not stored with this run; using current project fallback.",
        )
    return SpatialCalibration(
        pixel_per_mm=1.0,
        source="fallback_unverified",
        calibration={
            "pixel_per_mm": 1.0,
            "spatial_calibration_source": "fallback_unverified",
        },
        degraded_reason="Spatial calibration was not stored with this run; using unverified default.",
    )


def parse_profile_x_range(value: Any) -> tuple[float, float] | None:
    """Parse a display x range in profile coordinates (mm).

    Accepts a pair, an ``"xmin:xmax"`` string, or a positive width centered on
    zero. Returns ``None`` for automatic or invalid input.
    """
    if value in (None, "", "auto"):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        xmin = _float_or_none(value[0])
        xmax = _float_or_none(value[1])
        if xmin is not None and xmax is not None and xmin < xmax:
            return xmin, xmax
        return None
    if isinstance(value, str) and ":" in value:
        left, right = value.split(":", 1)
        xmin = _float_or_none(left)
        xmax = _float_or_none(right)
        if xmin is not None and xmax is not None and xmin < xmax:
            return xmin, xmax
        return None
    numeric = _float_or_none(value)
    if numeric is not None and numeric > 0:
        return -numeric / 2.0, numeric / 2.0
    return None


def format_profile_x_range(value: Any) -> str:
    """Format a range as ``"xmin:xmax"``, or ``""`` if it does not parse."""
    parsed = parse_profile_x_range(value)
    if parsed is None:
        return ""
    xmin, xmax = parsed
    return f"{xmin:g}:{xmax:g}"


_ALLOWED_COLORBAR_MODES = frozenset({"bottom", "none"})


def _resolve_colorbar_mode(value: Any) -> str:
    if value is None:
        return "bottom"
    text = str(value).strip().lower()
    if text == "right":  # accepted alias
        text = "bottom"
    if text not in _ALLOWED_COLORBAR_MODES:
        return "bottom"
    return text


@dataclass(frozen=True)
class ProfileVizParams:
    """Presentation parameters of the profile composite figure.

    Build from a raw mapping with :meth:`from_mapping`.
    """

    dpi: float = 150.0
    figure_width: float = 8.6
    figure_height: float = 5.8
    colorbar: str = "bottom"
    cmap: str = "RdBu_r"
    vmin: float | None = None
    vmax: float | None = None
    title: str | None = None

    @classmethod
    def from_mapping(cls, data: Any | None) -> ProfileVizParams:
        """Build a validated record from a mapping or ``None``.

        Unknown keys are ignored, and invalid values fall back to the defaults.
        """
        d = dict(data) if isinstance(data, dict) else {}
        title_raw = d.get("title")
        cmap = str(d.get("cmap"))
        return cls(
            dpi=_positive(d.get("dpi"), 150.0),
            figure_width=_positive(d.get("figure_width"), 8.6),
            figure_height=_positive(d.get("figure_height"), 5.8),
            colorbar=_resolve_colorbar_mode(d.get("colorbar")),
            cmap=cmap if cmap in colormaps else "RdBu_r",
            vmin=_float_or_none(d.get("vmin")),
            vmax=_float_or_none(d.get("vmax")),
            title=None if title_raw is None else str(title_raw),
        )
