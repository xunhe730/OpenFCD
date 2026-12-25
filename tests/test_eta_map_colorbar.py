"""The colorbar of a map view is readable at usual window sizes."""

from __future__ import annotations

import numpy as np
import pytest

from openfcd.gui.scenes.eta_map import EtaMap


@pytest.mark.parametrize("colorbar", ["right", "bottom"])
@pytest.mark.parametrize("size", [(560, 420), (1200, 800)])
def test_colorbar_labels_fit_in_the_view(qapp, colorbar: str, size: tuple[int, int]) -> None:
    view = EtaMap()
    view.resize(*size)
    view.show()
    qapp.processEvents()
    view.set_data(np.linspace(-0.4, 0.4, 1200).reshape(30, 40), colorbar=colorbar)
    view._canvas.draw()

    labels = view._cb.ax.get_tightbbox(view._canvas.get_renderer())
    figure = view._fig.bbox

    assert labels.x0 >= 0 and labels.y0 >= 0
    assert labels.x1 <= figure.x1 and labels.y1 <= figure.y1
