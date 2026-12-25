"""Drawing shared by the η and RMS map renderers."""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps

from openfcd.gui.scenes.viz_defaults import map_limits


def draw_map(
    ax,
    data: np.ndarray,
    viz_params: dict,
    *,
    cmap: str,
    label: str,
    title: str,
    zero_based: bool = False,
) -> None:
    """Draw ``data`` with the limits, colormap, colorbar and title of ``viz_params``.

    ``cmap`` and ``title`` apply where ``viz_params`` sets none.
    """
    colormap = colormaps[viz_params.get("cmap") or cmap].copy()
    colormap.set_bad((0, 0, 0, 0))
    vmin, vmax = map_limits(data, viz_params, zero_based=zero_based)
    image = ax.imshow(data, cmap=colormap, vmin=vmin, vmax=vmax, interpolation="nearest")
    location = viz_params.get("colorbar", "right")
    if location in ("right", "bottom"):
        ax.figure.colorbar(image, ax=ax, location=location, label=label, fraction=0.045, pad=0.03)
    ax.set_title(str(viz_params.get("title") or title))
    ax.set_axis_off()
