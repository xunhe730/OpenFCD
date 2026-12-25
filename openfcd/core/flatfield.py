"""Flat-field correction for non-uniform illumination."""

import numpy as np
from scipy.ndimage import gaussian_filter


def flatfield_normalize(
    img: np.ndarray, sigma: float = 300.0, bg_src: np.ndarray | None = None
) -> np.ndarray:
    """Divide out a Gaussian-blurred background to flatten illumination.

    ``sigma`` (px) must be much larger than the checkerboard period so that the
    background estimate does not remove carrier signal.

    The background is estimated from ``bg_src`` when given, else from ``img``.
    Passing the reference image as ``bg_src`` for both the reference and the
    deformed image divides both by the same background, so the correction itself
    does not contribute to the FCD phase difference.
    """
    img = img.astype(np.float64)
    source = bg_src.astype(np.float64) if bg_src is not None else img
    bg = gaussian_filter(source, sigma=sigma)
    out = img / np.maximum(bg, 1e-6)
    out *= bg.mean() / out.mean()
    return out
