"""Replace occluded pixels with a synthetic checkerboard.

The pattern is rebuilt from the carrier peaks of the reference image, which
preserves its phase and orientation, and is matched in intensity to the
surroundings of the patch.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.fft import fft2, ifft2

from openfcd.core.types import Carrier


def synthesize_from_carriers(i_ref: np.ndarray, carriers: Sequence[Carrier]) -> np.ndarray:
    """Rebuild a clean checkerboard with the same phase as the reference.

    Each carrier mask covers only one peak of a conjugate pair, so the contrast
    is half that of the reference carriers; :func:`intensity_match` restores it.
    """
    ref_fft = fft2(i_ref)
    keep = np.zeros_like(ref_fft)
    keep[0, 0] = ref_fft[0, 0]
    for c in carriers:
        keep[c.mask] = ref_fft[c.mask]
    syn = np.real(ifft2(keep))
    return syn


def intensity_match(
    syn_patch: np.ndarray,
    surround_target: np.ndarray,
    surround_syn: np.ndarray,
) -> np.ndarray:
    """Rescale ``syn_patch`` linearly so that the two surrounds have equal mean and spread."""
    a_t = surround_target.std() + 1e-6
    a_s = surround_syn.std() + 1e-6
    a = a_t / a_s
    b = surround_target.mean() - a * surround_syn.mean()
    return a * syn_patch + b


def inpaint_fft(
    img: np.ndarray, mask: np.ndarray, syn: np.ndarray, surround_dilate_px: int = 20
) -> np.ndarray:
    """Fill ``mask`` region of ``img`` with intensity-matched ``syn``."""
    if not mask.any():
        return img.astype(float).copy()
    from skimage.morphology import dilation, disk

    surround = dilation(mask, disk(surround_dilate_px)) & ~mask
    if not surround.any():
        surround = ~mask
    out = img.astype(float).copy()
    matched = intensity_match(syn[mask], img[surround], syn[surround])
    out[mask] = matched
    return out
