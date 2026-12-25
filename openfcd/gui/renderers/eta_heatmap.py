"""Heatmap of the surface height field η in mm."""

from __future__ import annotations

from typing import Literal

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

from openfcd.core.eta_view import crop_to_valid
from openfcd.gui.renderers._map import draw_map


class EtaHeatmapRenderer:
    """Draw η (mm) for one frame or the batch mean, cropped to the valid area by default.

    ``viz`` may set ``frame_idx``, ``cmap``, ``vmin``, ``vmax``, ``colorbar``,
    ``title`` and ``crop_to_valid``. Without a frame index, the first stored frame
    is drawn, or the batch mean if the run stores no frames.
    """

    figure_id = "eta_heatmap"

    def render(
        self,
        results,
        batch,
        viz,
        ax=None,
        *,
        mode: Literal["mean", "frame"] = "frame",
        frame_idx: int | None = None,
        crop_to_valid_pixels: bool = True,
    ) -> matplotlib.figure.Figure:
        params = dict(getattr(viz, "__dict__", {}))
        if mode == "frame" and frame_idx is None:
            frame_idx = params.get("frame_idx")
        if mode == "frame" and frame_idx is None:
            frame_idx = next(iter(results.list_frames(batch)), None)
        if mode == "mean" or frame_idx is None:
            eta = results.read_summary(batch, "eta_mean")
            title = "η heatmap (mean)"
        else:
            try:
                eta = results.read_frame(batch, int(frame_idx))
            except KeyError as exc:
                raise ValueError(f"Frame {frame_idx} has no height field in this run") from exc
            title = f"η heatmap (frame {frame_idx})"
        eta = np.asarray(eta, dtype=np.float64)
        if eta.ndim != 2 or eta.size <= 1:
            raise ValueError(f"No height field to draw: {title}")
        if params.get("crop_to_valid", crop_to_valid_pixels):
            eta = crop_to_valid(eta)
        if ax is None:
            _, ax = plt.subplots()
        draw_map(ax, eta, params, cmap="RdBu_r", label="η [mm]", title=title)
        return ax.figure
