"""Time series of the mean surface height."""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np


def _sample_frame_ids(frame_ids: list[int], max_points: int) -> list[int]:
    """Return at most *max_points* evenly spaced ids, or all if *max_points* <= 0."""
    if max_points <= 0 or len(frame_ids) <= max_points:
        return list(frame_ids)
    positions = np.linspace(0, len(frame_ids) - 1, int(max_points), dtype=int)
    return [frame_ids[int(pos)] for pos in np.unique(positions)]


class EtaTimeseriesRenderer:
    """Plot mean η (mm) per frame, sampling frames if stored means are missing."""

    figure_id = "eta_timeseries"

    def render(self, results, batch, viz, ax=None) -> matplotlib.figure.Figure:
        if ax is not None:
            fig = ax.figure
        else:
            fig, ax = plt.subplots()
        try:
            frame_ids = results.list_frames(batch)
            eta_vals: list[float] = []
            used_attrs = True
            for fid in frame_ids:
                attrs = results.read_frame_attrs(batch, fid)
                if "eta_mean_mm" not in attrs:
                    used_attrs = False
                    eta_vals = []
                    break
                eta_vals.append(float(attrs["eta_mean_mm"]))

            plotted_frame_ids = frame_ids
            sampled = False
            if not used_attrs:
                max_points = int(getattr(viz, "timeseries_max_points", 64) or 64)
                plotted_frame_ids = _sample_frame_ids(frame_ids, max_points)
                sampled = len(plotted_frame_ids) < len(frame_ids)
                eta_vals = [
                    float(np.nanmean(results.read_frame(batch, fid))) for fid in plotted_frame_ids
                ]

            ax.plot(plotted_frame_ids, eta_vals)
            ax.set_xlabel("Frame")
            ax.set_ylabel("η mean [mm]")
            if sampled:
                ax.set_title(f"η timeseries (sampled {len(plotted_frame_ids)}/{len(frame_ids)})")
            else:
                ax.set_title("η timeseries")
        except Exception:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        return fig
