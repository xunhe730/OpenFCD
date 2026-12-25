"""Matplotlib rendering of the profile composite figure.

The figure stacks a heatmap, an optional horizontal colorbar and a 1-D profile;
the heatmap and the profile share their x axis. Inputs are first validated into
a :class:`ProfileCompositeContext`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import matplotlib.figure
import numpy as np
from matplotlib import colormaps, font_manager
from matplotlib.patches import Rectangle

from openfcd.core.eta_view import compute_eta_color_range, crop_to_valid
from openfcd.core.profile.calibration import (
    ProfileVizParams,
    SpatialCalibration,
    _coerce_spatial_calibration,
    _nonnegative,
    _positive,
    parse_profile_x_range,
)
from openfcd.core.profile.measure import (
    BodySource,
    _body_bbox_from_polygon,
    _largest_nan_span,
    _nan_body_bbox,
)
from openfcd.core.profile.window import (
    ProfileLineLike,
    _crop_window,
    _line_points,
    extract_profile_window,
)

__all__ = [
    "PROFILE_COMPOSITE_DEFAULTS",
    "ProfileCompositeContext",
    "build_profile_composite_context",
    "render_profile_composite_context",
]


PROFILE_COMPOSITE_DEFAULTS: dict[str, Any] = {
    "cmap": "RdBu_r",
    "vmin": None,
    "vmax": None,
    "line_color": "red",
    "profile_color": "blue",
    "strip_mm": 2.0,
    "px_per_mm": 1.0,
    "y_range_mm": 30.0,
    "min_roi_width_mm": 160.0,
    "min_roi_height_mm": 50.0,
    "x_padding_mm": 5.0,
    "auto_crop": True,
    "x_range_mm": None,
    "title": None,
    "dpi": 150,
}

PROFILE_MARGIN_LEFT = 0.12
PROFILE_MARGIN_RIGHT = 0.97
PROFILE_MARGIN_TOP = 0.95
PROFILE_MARGIN_BOTTOM = 0.11
PROFILE_HSPACE = 0.26
PROFILE_CBAR_HEIGHT_IN = 0.24
PROFILE_BOTTOM_HEIGHT_IN = 2.6
PROFILE_MIN_TOP_HEIGHT_IN = 1.25
PROFILE_SERIF_CANDIDATES = ("Times New Roman", "STIX Two Text", "STIXGeneral", "DejaVu Serif")
PROFILE_TITLE_SIZE = 18
PROFILE_LABEL_SIZE = 16
PROFILE_TICK_SIZE = 13
PROFILE_CBAR_LABEL_SIZE = 15
PROFILE_CBAR_TICK_SIZE = 12


@lru_cache(maxsize=1)
def _profile_serif_family() -> list[str]:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = [name for name in PROFILE_SERIF_CANDIDATES if name in installed]
    return family or ["DejaVu Serif"]


@dataclass(frozen=True)
class ProfileCompositeContext:
    """Fully resolved input of the profile composite renderer."""

    eta: np.ndarray | None
    frame_idx: int | None
    frame_name: str | None
    run_id: str | None
    profile_line: ProfileLineLike | None
    viz_params: dict[str, Any]
    px_per_mm: float
    strip_mm: float
    y_range_mm: float
    min_roi_width_mm: float
    min_roi_height_mm: float
    x_padding_mm: float
    x_range_mm: tuple[float, float] | None
    auto_crop: bool
    line_color: str
    profile_color: str
    body_polygon_rc: list[tuple[float, float]] | None
    body_source: BodySource
    degraded_reason: str | None
    spatial_calibration_source: str = "fallback_unverified"
    spatial_calibration: dict[str, Any] | None = None
    batch: str = "default"


def build_profile_composite_context(
    *,
    eta: np.ndarray | None,
    profile_line: Any,
    viz_params: dict[str, Any] | None = None,
    frame_idx: int | None = None,
    frame_name: str | None = None,
    run_id: str | None = None,
    batch: str = "default",
    body_polygon_rc: list[tuple[float, float]] | None = None,
    body_source: BodySource = "fallback",
    degraded_reason: str | None = None,
    spatial_calibration: SpatialCalibration | dict[str, Any] | None = None,
) -> ProfileCompositeContext:
    """Validate loosely typed inputs into a render context."""
    defaults = PROFILE_COMPOSITE_DEFAULTS
    params = dict(defaults)
    params.update(dict(viz_params or {}))
    resolved_calibration = _coerce_spatial_calibration(spatial_calibration)
    if resolved_calibration is None:
        legacy_px = _positive(params.get("px_per_mm"), float(defaults.get("px_per_mm", 1.0)))
        resolved_calibration = SpatialCalibration(
            pixel_per_mm=legacy_px,
            source="fallback_unverified",
            calibration={
                "pixel_per_mm": legacy_px,
                "spatial_calibration_source": "fallback_unverified",
            },
            degraded_reason="Spatial calibration was not supplied; using unverified fallback.",
        )
    px_per_mm = resolved_calibration.pixel_per_mm
    strip_mm = _nonnegative(params.get("strip_mm"), float(defaults.get("strip_mm", 2.0)))
    y_range_mm = _positive(params.get("y_range_mm"), float(defaults.get("y_range_mm", 30.0)))
    min_roi_width_mm = _positive(
        params.get("min_roi_width_mm"),
        float(defaults.get("min_roi_width_mm", 160.0)),
    )
    min_roi_height_mm = _positive(
        params.get("min_roi_height_mm"),
        float(defaults.get("min_roi_height_mm", 50.0)),
    )
    x_padding_mm = _nonnegative(
        params.get("x_padding_mm"),
        float(defaults.get("x_padding_mm", 5.0)),
    )
    line = _line_points(profile_line)

    reason = degraded_reason
    if eta is None or np.asarray(eta).size == 0:
        reason = reason or "No eta frame"
    elif line is None:
        reason = reason or "Draw a profile line on the eta frame first"
    elif body_source == "fallback" and body_polygon_rc is None:
        reason = reason or "No annotation geometry; using fallback body detection"
    if resolved_calibration.degraded_reason:
        reason = (
            f"{reason}; {resolved_calibration.degraded_reason}"
            if reason
            else resolved_calibration.degraded_reason
        )

    return ProfileCompositeContext(
        eta=None if eta is None else np.asarray(eta, dtype=float),
        frame_idx=frame_idx,
        frame_name=frame_name,
        run_id=run_id,
        batch=batch,
        profile_line=line,
        viz_params=params,
        px_per_mm=px_per_mm,
        strip_mm=strip_mm,
        y_range_mm=y_range_mm,
        min_roi_width_mm=min_roi_width_mm,
        min_roi_height_mm=min_roi_height_mm,
        x_padding_mm=x_padding_mm,
        x_range_mm=parse_profile_x_range(params.get("x_range_mm")),
        auto_crop=bool(params.get("auto_crop", True)),
        line_color=str(params.get("line_color") or "red"),
        profile_color=str(params.get("profile_color") or "blue"),
        body_polygon_rc=body_polygon_rc,
        body_source=body_source,
        degraded_reason=reason,
        spatial_calibration_source=resolved_calibration.source,
        spatial_calibration=resolved_calibration.calibration,
    )


def _ensure_figure_height(
    fig_width: float,
    fig_height: float,
    x_span: float,
    y_span: float,
) -> float:
    width_frac = PROFILE_MARGIN_RIGHT - PROFILE_MARGIN_LEFT
    height_frac = PROFILE_MARGIN_TOP - PROFILE_MARGIN_BOTTOM
    top_height_in = max(
        PROFILE_MIN_TOP_HEIGHT_IN,
        fig_width * width_frac * (y_span / max(x_span, 1e-9)),
    )
    needed_height_in = (top_height_in + PROFILE_CBAR_HEIGHT_IN + PROFILE_BOTTOM_HEIGHT_IN) / max(
        height_frac * (1.0 - PROFILE_HSPACE * 2), 1e-6
    )
    return max(fig_height, needed_height_in)


def _layout_rects(
    fig_width: float,
    fig_height: float,
    x_span: float,
    y_span: float,
    *,
    include_colorbar: bool = True,
) -> dict[str, list[float]]:
    width_frac = PROFILE_MARGIN_RIGHT - PROFILE_MARGIN_LEFT
    height_in = max(fig_height, 1e-9)
    # The labels have a fixed size, so the space for them is set in inches.
    top_frac = min(PROFILE_MARGIN_TOP, 1.0 - 0.40 / height_in)
    bottom_frac = max(PROFILE_MARGIN_BOTTOM, 0.62 / height_in)
    available_frac = top_frac - bottom_frac
    map_gap_frac = 0.22 / height_in
    cbar_gap_frac = 0.62 / height_in if include_colorbar else 0.0
    gaps_frac = map_gap_frac + cbar_gap_frac

    top_height_frac = max(
        PROFILE_MIN_TOP_HEIGHT_IN / max(fig_height, 1e-9),
        width_frac * fig_width * (y_span / max(x_span, 1e-9)) / max(fig_height, 1e-9),
    )
    cbar_height_frac = PROFILE_CBAR_HEIGHT_IN / max(fig_height, 1e-9) if include_colorbar else 0.0
    profile_height_frac = max(PROFILE_BOTTOM_HEIGHT_IN / max(fig_height, 1e-9), 0.18)

    total_height_frac = top_height_frac + cbar_height_frac + profile_height_frac + gaps_frac
    if total_height_frac > available_frac:
        shrinkable = max(top_height_frac + cbar_height_frac + profile_height_frac, 1e-9)
        scale = max((available_frac - gaps_frac) / shrinkable, 0.4)
        top_height_frac *= scale
        cbar_height_frac *= scale
        profile_height_frac *= scale

    top_y = top_frac - top_height_frac
    if include_colorbar:
        cbar_y = top_y - map_gap_frac - cbar_height_frac
        profile_y = cbar_y - cbar_gap_frac - profile_height_frac
    else:
        cbar_y = 0.0
        profile_y = top_y - map_gap_frac - profile_height_frac

    # With aspect="equal" the map can end up narrower than its rectangle. Give
    # all axes that effective width so the shared x axis stays aligned.
    rect_w_in = fig_width * width_frac
    rect_h_in = fig_height * top_height_frac
    if rect_h_in > 0 and y_span > 0:
        equal_aspect_w_in = rect_h_in * (x_span / y_span)
        effective_w_in = min(rect_w_in, equal_aspect_w_in)
    else:
        effective_w_in = rect_w_in
    effective_w_frac = effective_w_in / max(fig_width, 1e-9)
    left_frac = PROFILE_MARGIN_LEFT + (width_frac - effective_w_frac) / 2.0

    cbar_w_frac = effective_w_frac * 0.40
    cbar_left_frac = left_frac + (effective_w_frac - cbar_w_frac) / 2.0
    return {
        "map": [left_frac, top_y, effective_w_frac, top_height_frac],
        "cbar": [cbar_left_frac, cbar_y, cbar_w_frac, cbar_height_frac],
        "profile": [left_frac, profile_y, effective_w_frac, profile_height_frac],
    }


def _empty_figure(fig: matplotlib.figure.Figure, message: str) -> matplotlib.figure.Figure:
    ax = fig.add_subplot(111)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontfamily=_profile_serif_family(),
        fontsize=PROFILE_LABEL_SIZE,
    )
    ax.set_axis_off()
    return fig


def _apply_profile_typography(ax_map, ax_profile, cbar) -> None:
    for ax in (ax_map, ax_profile):
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(_profile_serif_family())
            label.set_fontsize(PROFILE_TICK_SIZE)
        ax.xaxis.label.set_fontfamily(_profile_serif_family())
        ax.yaxis.label.set_fontfamily(_profile_serif_family())
        ax.xaxis.label.set_fontsize(PROFILE_LABEL_SIZE)
        ax.yaxis.label.set_fontsize(PROFILE_LABEL_SIZE)
        ax.title.set_fontfamily(_profile_serif_family())
        ax.title.set_fontsize(PROFILE_TITLE_SIZE)
    if cbar is not None:
        cbar.ax.xaxis.label.set_fontfamily(_profile_serif_family())
        cbar.ax.xaxis.label.set_fontsize(PROFILE_CBAR_LABEL_SIZE)
        for label in cbar.ax.get_xticklabels():
            label.set_fontfamily(_profile_serif_family())
            label.set_fontsize(PROFILE_CBAR_TICK_SIZE)


def render_profile_composite_context(
    context: ProfileCompositeContext,
    *,
    fig: matplotlib.figure.Figure | None = None,
    frame_label: str | None = None,
    layout_mode: str = "preview",
) -> matplotlib.figure.Figure:
    """Render the figure from a resolved context.

    An existing ``fig`` is cleared and reused. With ``layout_mode="preview"`` its
    size and dpi are left unchanged.
    """
    viz = ProfileVizParams.from_mapping(context.viz_params)
    dpi = viz.dpi
    if fig is None:
        fig = matplotlib.figure.Figure(figsize=(7.0, 5.0), dpi=dpi)
    else:
        fig.clear()

    fallback_w = viz.figure_width
    fallback_h = viz.figure_height
    colorbar_mode = viz.colorbar

    # In preview mode the Qt canvas owns the figure size, which is only read.
    # Otherwise the size follows the aspect ratio of the data.
    def _resolve_fig_size(
        *, x_span: float | None = None, y_span: float | None = None
    ) -> tuple[float, float]:
        if layout_mode == "preview":
            cur_w, cur_h = fig.get_size_inches()
            fw = float(cur_w) if cur_w > 1e-3 else fallback_w
            fh = float(cur_h) if cur_h > 1e-3 else fallback_h
            return fw, fh
        fh = (
            fallback_h
            if (x_span is None or y_span is None)
            else _ensure_figure_height(fallback_w, fallback_h, x_span, y_span)
        )
        return fallback_w, fh

    def _apply_fig_size(fw: float, fh: float) -> None:
        # Changing size or dpi under a Qt canvas desynchronizes the Agg buffer
        # from the widget pixels.
        if layout_mode == "preview":
            return
        fig.set_size_inches(fw, fh, forward=True)
        fig.set_dpi(dpi)

    if context.eta is None or context.eta.size == 0:
        fig_w, fig_h = _resolve_fig_size()
        _apply_fig_size(fig_w, fig_h)
        return _empty_figure(fig, context.degraded_reason or "No eta frame")
    if context.profile_line is None:
        fig_w, fig_h = _resolve_fig_size()
        _apply_fig_size(fig_w, fig_h)
        return _empty_figure(
            fig, context.degraded_reason or "Draw a profile line on the eta frame first"
        )

    full_window = extract_profile_window(
        context.eta,
        context.profile_line,
        px_per_mm=context.px_per_mm,
        strip_mm=context.strip_mm,
        y_range_mm=context.y_range_mm,
        x_range_mm=context.x_range_mm,
        x_padding_mm=context.x_padding_mm,
        min_roi_width_mm=context.min_roi_width_mm,
        min_roi_height_mm=context.min_roi_height_mm,
        auto_crop=context.auto_crop,
    )
    body_bbox = _body_bbox_from_polygon(
        context.profile_line, context.body_polygon_rc, context.px_per_mm
    )
    if body_bbox is None and context.body_source == "fallback":
        body_bbox = _nan_body_bbox(full_window)
    body_span = None if body_bbox is None else (body_bbox[0], body_bbox[1])

    window = _crop_window(full_window, context.x_range_mm, context.y_range_mm)
    if context.x_range_mm is not None and (
        window.x_mm.size < 2 or not np.isfinite(window.eta).any()
    ):
        lo, hi = context.x_range_mm
        fig_w, fig_h = _resolve_fig_size()
        _apply_fig_size(fig_w, fig_h)
        return _empty_figure(fig, f"No data in the x range {lo:g}:{hi:g} mm")
    x_mm = window.x_mm
    y_mm = window.profile_mm
    if body_span is None:
        body_span = _largest_nan_span(x_mm, y_mm)

    # Take percentiles over the whole cropped frame, not the line-aligned
    # region, to match the color range of the other eta views.
    vmin, vmax = compute_eta_color_range(
        crop_to_valid(context.eta),
        SimpleNamespace(eta_vmin_mm=viz.vmin, eta_vmax_mm=viz.vmax),
    )
    title = (
        viz.title
        or frame_label
        or (
            f"Profile Composite - frame {context.frame_idx}"
            if context.frame_idx is not None
            else "Profile Composite"
        )
    )

    x_span = max(abs(float(window.x_mm[-1] - window.x_mm[0])), 1e-9)
    y_span = max(abs(float(window.y_mm[-1] - window.y_mm[0])), 1e-9)
    fig_w, fig_h = _resolve_fig_size(x_span=x_span, y_span=y_span)
    _apply_fig_size(fig_w, fig_h)
    rects = _layout_rects(fig_w, fig_h, x_span, y_span, include_colorbar=colorbar_mode == "bottom")
    ax_map = fig.add_axes(rects["map"])
    ax_cbar = fig.add_axes(rects["cbar"]) if colorbar_mode == "bottom" else None
    ax_profile = fig.add_axes(rects["profile"], sharex=ax_map)

    cmap_obj = colormaps.get_cmap(viz.cmap).copy()
    cmap_obj.set_bad("white")
    # The y axis points up, which keeps the handedness of the camera image.
    extent = (
        float(window.x_mm[0]),
        float(window.x_mm[-1]),
        float(window.y_mm[0]),
        float(window.y_mm[-1]),
    )
    im = ax_map.imshow(
        window.eta,
        cmap=cmap_obj,
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        aspect="equal",
        origin="lower",
        interpolation="bilinear",
    )
    ax_map.set_aspect("equal", adjustable="box", anchor="C")
    ax_map.set_xlim(extent[0], extent[1])
    ax_map.set_ylim(extent[2], extent[3])
    if body_bbox is not None:
        x0, x1, y0, y1 = body_bbox
        if x1 >= window.x_mm[0] and x0 <= window.x_mm[-1]:
            ax_map.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    facecolor="0.55",
                    edgecolor="white",
                    linewidth=1.0,
                    zorder=4,
                )
            )
    ax_map.axhline(0.0, linestyle="--", color=context.line_color, linewidth=1.2, zorder=6)
    ax_map.set_title(str(title))
    ax_map.set_ylabel("offset y (mm)")
    if context.spatial_calibration_source == "fallback_unverified":
        ax_map.text(
            0.01,
            0.96,
            "Unverified spatial calibration",
            ha="left",
            va="top",
            transform=ax_map.transAxes,
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.85},
            zorder=8,
        )
    ax_map.tick_params(labelbottom=False, labelsize=PROFILE_TICK_SIZE, pad=4)
    ax_map.margins(x=0, y=0)
    cbar = None
    if ax_cbar is not None:
        cbar = fig.colorbar(im, cax=ax_cbar, orientation="horizontal")
        cbar.set_label(r"$\eta$ (mm)", labelpad=6)
        cbar.ax.tick_params(labelsize=PROFILE_CBAR_TICK_SIZE, pad=2)

    ax_profile.plot(x_mm, y_mm, color=context.profile_color, linewidth=1.6)
    ax_profile.axhline(0.0, color="0.55", linewidth=0.8)
    ax_profile.set_xlabel("x (mm)")
    ax_profile.set_ylabel("Wave height η (mm)")
    ax_profile.grid(True, alpha=0.22)
    ax_profile.tick_params(labelsize=PROFILE_TICK_SIZE, pad=4)

    if body_span is not None:
        ax_profile.axvspan(*body_span, color="0.55", alpha=0.85, zorder=0)
    ax_profile.set_xlim(float(window.x_mm[0]), float(window.x_mm[-1]))
    _apply_profile_typography(ax_map, ax_profile, cbar)
    return fig
