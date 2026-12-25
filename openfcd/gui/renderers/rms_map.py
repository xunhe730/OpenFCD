"""Map of the temporal RMS of the surface height."""

from __future__ import annotations

import matplotlib.figure
import matplotlib.pyplot as plt

from openfcd.gui.renderers._map import draw_map
from openfcd.gui.scenes.rms_data import scene_rms


class RmsMapRenderer:
    """Draw the η RMS (mm) on a scale that starts at zero unless ``viz`` sets ``vmin``.

    ``viz`` may set ``frame_indices``, ``cmap``, ``vmin``, ``vmax``, ``colorbar``
    and ``title``. Without frame indices, the stored summary of the batch is drawn.
    """

    figure_id = "rms_map"

    def render(self, results, batch, viz, ax=None) -> matplotlib.figure.Figure:
        params = dict(getattr(viz, "__dict__", {}))
        frame_indices = params.get("frame_indices")
        if frame_indices is None:
            rms = results.read_summary(batch, "eta_rms")
        else:
            rms = scene_rms(results, batch, frame_indices)
        if rms is None:
            raise ValueError("None of the selected frames has a height field")
        if ax is None:
            _, ax = plt.subplots()
        draw_map(
            ax,
            rms,
            params,
            cmap="magma",
            label="η RMS [mm]",
            title="η RMS map",
            zero_based=True,
        )
        return ax.figure
