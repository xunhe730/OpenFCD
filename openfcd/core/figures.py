"""Figure identifiers, the renderer protocol and the renderer registry.

:data:`RENDERERS` is filled when :mod:`openfcd.gui.renderers` is imported.
Every id in :data:`FIGURE_IDS` needs a renderer there.
"""

from typing import TYPE_CHECKING, Protocol

import matplotlib.figure

if TYPE_CHECKING:
    import matplotlib.axes

FIGURE_IDS = frozenset(
    {
        "eta_heatmap",
        "wavelength_profile",
        "rms_map",
        "sample_grid",
        "eta_timeseries",
    }
)


class FigureRenderer(Protocol):
    """Draw one kind of figure from stored results."""

    figure_id: str

    def render(
        self,
        results: "object",
        batch: str,
        viz: "object",
        ax: "matplotlib.axes.Axes | None" = None,
    ) -> matplotlib.figure.Figure: ...


RENDERERS: dict[str, "FigureRenderer"] = {}
