"""Core data types.

This module is a leaf, so that other modules can use these types without
importing the FFT code in :mod:`openfcd.core.fcd`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Carrier:
    """One carrier peak of the reference pattern and its demodulation data."""

    pixel_loc: tuple  # (row, col) of the peak in the fftshifted spectrum
    k_loc: np.ndarray  # (ky, kx) in rad/px
    krad: float  # radius of the pass-band disk, in spectrum pixels
    mask: np.ndarray  # boolean pass band, in unshifted FFT layout
    ccsgn: np.ndarray  # conjugate of the band-passed reference
