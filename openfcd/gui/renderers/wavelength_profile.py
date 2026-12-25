"""Composite figure of a height field and its line profile."""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt

from openfcd.core.profile import (
    ProfileCompositeContext,
    build_profile_composite_context,
    render_profile_composite_context,
    resolve_spatial_calibration,
)


class ProfileCompositeRenderer:
    """Render a profile composite from a prepared context or from viz settings."""

    figure_id = "wavelength_profile"

    def render(self, results, batch, viz, ax=None) -> matplotlib.figure.Figure:
        layout_mode = getattr(viz, "layout_mode", "preview")
        if ax is not None:
            fig = ax.figure
        else:
            fig = plt.figure(figsize=(7.0, 5.0), constrained_layout=True)
        if isinstance(viz, ProfileCompositeContext):
            return render_profile_composite_context(viz, fig=fig, layout_mode=layout_mode)
        frame_idx = getattr(viz, "frame_idx", None)
        profile_line = getattr(viz, "profile_line", None)
        if layout_mode == "export" and profile_line is None:
            raise ValueError(f"Frame {frame_idx} has no profile line. Draw one first.")
        eta = None
        frame_attrs = {}
        try:
            if frame_idx is not None:
                eta = results.read_frame(batch, int(frame_idx))
                try:
                    frame_attrs = dict(results.read_frame_attrs(batch, int(frame_idx)))
                except Exception:
                    frame_attrs = {}
        except Exception as exc:
            if layout_mode == "export":
                raise ValueError(f"Could not read frame {frame_idx}: {exc}") from exc
            eta = None
        frame_name = getattr(viz, "frame_name", None)
        if frame_name is None and frame_attrs.get("frame_path"):
            from pathlib import Path

            frame_name = Path(str(frame_attrs["frame_path"])).name
        spatial_calibration = getattr(viz, "spatial_calibration", None)
        if spatial_calibration is None:
            try:
                spatial_calibration = resolve_spatial_calibration(
                    results,
                    batch,
                    int(frame_idx) if frame_idx is not None else None,
                    getattr(viz, "run_manifest", None),
                    getattr(viz, "project_model", None),
                )
            except Exception:
                spatial_calibration = None
        context = build_profile_composite_context(
            eta=eta,
            profile_line=profile_line,
            viz_params=getattr(viz, "__dict__", {}),
            frame_idx=frame_idx,
            frame_name=frame_name,
            run_id=getattr(viz, "run_id", None),
            batch=batch,
            body_polygon_rc=getattr(viz, "body_polygon_rc", None),
            body_source=getattr(viz, "body_source", "fallback"),
            degraded_reason=getattr(viz, "degraded_reason", None),
            spatial_calibration=spatial_calibration,
        )
        return render_profile_composite_context(
            context,
            fig=fig,
            layout_mode=layout_mode,
        )


WavelengthProfileRenderer = ProfileCompositeRenderer
