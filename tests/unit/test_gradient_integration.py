"""Accuracy of ``fftinvgrad`` on the borders and near the Nyquist frequency."""

import numpy as np
import pytest

from openfcd.core.fcd import fftinvgrad


@pytest.mark.parametrize("shape", [(120, 160), (121, 161), (120, 161)])
@pytest.mark.parametrize(
    "border",
    [np.s_[:, 0], np.s_[:, -1], np.s_[0, :], np.s_[-1, :]],
    ids=["left", "right", "top", "bottom"],
)
def test_borders_of_a_periodic_field_are_accurate(shape, border):
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(float)
    kx, ky = 4 * np.pi / width, 4 * np.pi / height
    field = 5.0 * np.sin(kx * x) * np.sin(ky * y)
    fx = 5.0 * kx * np.cos(kx * x) * np.sin(ky * y)
    fy = 5.0 * ky * np.sin(kx * x) * np.cos(ky * y)

    error = fftinvgrad(fx, fy) - field
    error -= np.median(error)

    assert np.abs(error[border]).max() < 0.005


@pytest.mark.parametrize("axis", [0, 1])
def test_shortest_resolved_wave_keeps_its_amplitude(axis):
    size = 64
    k = 2 * np.pi * (size // 2 - 1) / size
    y, x = np.mgrid[:size, :size].astype(float)
    slope = k * np.cos(k * (y, x)[axis])
    zero = np.zeros_like(slope)

    field = fftinvgrad(zero, slope) if axis == 0 else fftinvgrad(slope, zero)

    interior = field[8:-8, 8:-8]
    assert np.ptp(interior) / 2 == pytest.approx(1.0, abs=0.1)
