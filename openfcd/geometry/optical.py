"""Effective optical depth and height scaling of a layered optical stack."""

from __future__ import annotations

from openfcd.io.project import GeometryConfig, OpticalLayer

_VALID_PRESETS = frozenset({"pattern_below_window", "immersed_pattern", "custom"})


def get_default_layers(
    preset: str,
    *,
    glass_thickness_mm: float | None = None,
    fluid_depth_mm: float | None = None,
) -> list[OpticalLayer]:
    """Return the default optical layers of a preset.

    Args:
        preset: ``"pattern_below_window"``, ``"immersed_pattern"`` or ``"custom"``.
        glass_thickness_mm: Window thickness; used by ``pattern_below_window``.
        fluid_depth_mm: Liquid depth; defaults depend on the preset.

    Returns:
        Layers ordered from the pattern up to the free surface. Empty for
        ``"custom"`` and unknown presets.
    """
    if preset == "pattern_below_window":
        glass_mm = 3.0 if glass_thickness_mm is None else glass_thickness_mm
        fluid_mm = 12.0 if fluid_depth_mm is None else fluid_depth_mm
        return [
            OpticalLayer(thickness_mm=glass_mm, medium="glass", n=1.5),
            OpticalLayer(thickness_mm=fluid_mm, medium="water", n=1.333),
        ]
    if preset == "immersed_pattern":
        fluid_mm = 10.0 if fluid_depth_mm is None else fluid_depth_mm
        return [
            OpticalLayer(thickness_mm=fluid_mm, medium="water", n=1.333),
        ]
    return []


class OpticalGeometry:
    """Derived optical parameters of a layer stack.

    Layers are ordered from the pattern upwards; the last one is the medium below
    the free surface, with air above it.
    """

    def __init__(self, geometry: GeometryConfig):
        layers = geometry.optical_stack.layers
        if not layers:
            raise ValueError("optical_stack.layers must not be empty")
        if geometry.pattern_period_mm <= 0:
            raise ValueError("geometry.pattern_period_mm must be positive")
        if any(L.thickness_mm < 0 or L.n <= 0 for L in layers):
            raise ValueError("Optical layers need thickness_mm >= 0 and n > 0")
        if not any(L.thickness_mm > 0 for L in layers):
            raise ValueError("At least one optical layer needs a positive thickness_mm")
        n_top = layers[-1].n
        if n_top <= 1.0:
            raise ValueError("The last optical layer is the liquid and needs n > 1")
        n_air = 1.0
        self._alpha = 1.0 - n_air / n_top
        # A denser layer bends the ray toward the normal and shifts it less, so each
        # thickness is weighted by n_top / n (Moisy et al. 2009, Eq. 14).
        self._h_p_eff_mm = sum(L.thickness_mm * n_top / L.n for L in layers)
        self._K_per_mm = 1.0 / (self._alpha * self._h_p_eff_mm)
        self._pattern_period_mm = geometry.pattern_period_mm

    @property
    def alpha(self) -> float:
        """Refraction factor ``1 - 1 / n`` of the layer below the free surface."""
        return self._alpha

    @property
    def h_p_eff_mm(self) -> float:
        """Effective optical distance from the pattern to the free surface."""
        return self._h_p_eff_mm

    @property
    def K_per_mm(self) -> float:
        """Surface slope per mm of apparent pattern displacement."""
        return self._K_per_mm

    @property
    def pattern_period_mm(self) -> float:
        """Side of one checkerboard cell, not a full black-white period."""
        return self._pattern_period_mm
