"""Streaming aggregation of per-frame results."""

from __future__ import annotations

import numpy as np


class EtaAccumulator:
    """Per-pixel mean and RMS of eta frames, ignoring non-finite samples.

    Frames whose shape differs from the first one are skipped.
    """

    def __init__(self) -> None:
        self._sum: np.ndarray | None = None
        self._sum_sq: np.ndarray | None = None
        self._count: np.ndarray | None = None
        self.n_frames = 0

    def update(self, eta: np.ndarray) -> None:
        if self._sum is None:
            self._sum = np.zeros(eta.shape, dtype=np.float64)
            self._sum_sq = np.zeros(eta.shape, dtype=np.float64)
            self._count = np.zeros(eta.shape, dtype=np.int64)
        if eta.shape != self._sum.shape:
            return
        valid = np.isfinite(eta)
        samples = eta[valid]
        self._sum[valid] += samples
        self._sum_sq[valid] += samples**2
        self._count[valid] += 1
        self.n_frames += 1

    def mean_and_rms(self) -> tuple[np.ndarray, np.ndarray]:
        """Return both fields, NaN where no sample exists; needs at least one frame."""
        count = np.where(self._count > 0, self._count, np.nan)
        return self._sum / count, np.sqrt(self._sum_sq / count)
