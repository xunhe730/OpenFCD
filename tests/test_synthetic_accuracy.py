"""End-to-end accuracy on a checkerboard image refracted by a known surface."""

import numpy as np
import pytest

from openfcd.geometry.optical import OpticalGeometry
from openfcd.io.project import GeometryConfig, OpticalLayer, OpticalStack
from openfcd.pipeline.compute import GeomParams
from openfcd.pipeline.frame import FrameInputs, FrameResult, ProcessParams, compute_frame

PIXELS_PER_CELL = 8
CELL_MM = 1.0
AMPLITUDE_MM = 0.05
SIZE = 512

STACKS = {
    "water": [OpticalLayer(thickness_mm=10.0, medium="water", n=1.333)],
    "acrylic and water": [
        OpticalLayer(thickness_mm=4.0, medium="acrylic", n=1.49),
        OpticalLayer(thickness_mm=10.0, medium="water", n=1.333),
    ],
}


def _pattern(x_px: np.ndarray, y_px: np.ndarray) -> np.ndarray:
    k = np.pi / PIXELS_PER_CELL
    return 128.0 + 90.0 * np.sin(k * x_px) * np.sin(k * y_px)


def _effective_depth_by_ray_tracing(layers: list[OpticalLayer]) -> float:
    """Lateral ray shift per unit surface slope, divided by (1 - 1/n)."""
    slope = 1e-5
    n_top = layers[-1].n
    refracted = np.arcsin(np.sin(slope) / n_top)
    tilt = slope - refracted
    invariant = n_top * np.sin(tilt)
    shift = sum(layer.thickness_mm * np.tan(np.arcsin(invariant / layer.n)) for layer in layers)
    return shift / (slope * (1.0 - 1.0 / n_top))


def _reconstruct(layers: list[OpticalLayer], shift_px: np.ndarray) -> FrameResult:
    optics = OpticalGeometry(
        GeometryConfig(
            pattern_period_mm=CELL_MM,
            optical_stack=OpticalStack(preset="custom", layers=layers),
        )
    )
    y, x = np.mgrid[:SIZE, :SIZE].astype(float)
    return compute_frame(
        FrameInputs(
            ref_img=_pattern(x, y),
            def_img=_pattern(x + shift_px, y),
            geom=GeomParams(
                pattern_period_mm=CELL_MM, alpha=optics.alpha, h_p_eff_mm=optics.h_p_eff_mm
            ),
            process=ProcessParams(
                flatfield_sigma_auto=False,
                flatfield_sigma=300.0,
                taper_alpha=0.08,
                edge_nan_mm=3.0,
                detrend="plane",
                auto_scale_ref=False,
                highpass_sigma_px=0.0,
                small_hole_fill_radius_mm=0.0,
            ),
            roi_box=None,
            robot_poly=None,
            fast_preview=False,
            ref_shape=(SIZE, SIZE),
        )
    )


@pytest.mark.parametrize("layers", STACKS.values(), ids=STACKS.keys())
def test_recovers_a_known_wave(layers):
    x = np.arange(SIZE, dtype=float)[None, :]
    px_per_mm = PIXELS_PER_CELL / CELL_MM
    k = 2 * np.pi * 4 / SIZE  # rad/px
    eta = np.broadcast_to(AMPLITUDE_MM * np.cos(k * x), (SIZE, SIZE))
    slope = -AMPLITUDE_MM * k * px_per_mm * np.sin(k * x)
    depth_mm = _effective_depth_by_ray_tracing(layers)
    shift_px = (1.0 - 1.0 / layers[-1].n) * depth_mm * slope * px_per_mm

    result = _reconstruct(layers, shift_px)

    interior = slice(SIZE // 4, 3 * SIZE // 4)
    measured = result.eta_mm[interior, interior]
    expected = eta[interior, interior]
    basis = expected - expected.mean()
    gain = float(np.sum((measured - measured.mean()) * basis) / np.sum(basis**2))
    assert np.isfinite(measured).all()
    assert gain == pytest.approx(1.0, abs=0.02)


def test_camera_shift_is_not_an_integration_error():
    x = np.arange(SIZE, dtype=float)[None, :]
    wave = 0.8 * np.sin(2 * np.pi * 10 / SIZE * x + 1.0)

    def residual(shift_px):
        attrs = _reconstruct(STACKS["water"], shift_px).diagnostics["qc_attrs"]
        return attrs["poisson_residual_rms"] / attrs["slope_rms"]

    assert residual(wave) < 0.1
    assert residual(wave + 0.3) < 0.1
