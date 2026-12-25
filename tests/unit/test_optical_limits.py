"""Optical settings without a physical meaning are rejected with a clear message."""

from __future__ import annotations

import pytest

from openfcd.geometry.optical import OpticalGeometry
from openfcd.io.project import GeometryConfig


@pytest.mark.parametrize(
    ("period", "layers", "message"),
    [
        (0.0, [(12.0, 1.333)], "pattern_period_mm must be positive"),
        (1.2, [(-3.0, 1.5), (12.0, 1.333)], "thickness_mm >= 0"),
        (1.2, [(0.0, 1.333)], "positive thickness_mm"),
        (1.2, [(12.0, 1.0)], "needs n > 1"),
    ],
)
def test_impossible_optics(period: float, layers: list[tuple], message: str) -> None:
    geometry = GeometryConfig.model_validate(
        {
            "pattern_period_mm": period,
            "optical_stack": {
                "preset": "custom",
                "layers": [{"thickness_mm": t, "medium": "x", "n": n} for t, n in layers],
            },
        }
    )
    with pytest.raises(ValueError, match=message):
        OpticalGeometry(geometry)
