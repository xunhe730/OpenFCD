from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use("Agg")

from openfcd.gui.renderers.sample_grid import SampleGridRenderer


class _Results:
    def list_frames(self, batch: str) -> list[str]:
        return [str(index) for index in range(4)]

    def read_frame(self, batch: str, frame_id: str) -> np.ndarray:
        return np.zeros((2, 2), dtype=np.float32)


def test_sample_grid_renders_multiple_frames() -> None:
    fig = SampleGridRenderer().render(_Results(), "default", None)
    try:
        assert len(fig.axes) == 6
        assert [axis.get_title() for axis in fig.axes[:4]] == ["#0", "#1", "#2", "#3"]
    finally:
        matplotlib.pyplot.close(fig)
