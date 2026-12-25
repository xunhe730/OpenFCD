"""RMS height of a scene's frames, shared by the scene view and the figure export."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def scene_rms(
    store,
    batch: str,
    frame_indices: Sequence[int],
    is_cancelled: Callable[[], bool] = lambda: False,
) -> np.ndarray | None:
    """Return sqrt(mean(η²)) per pixel over ``frame_indices``, ignoring NaN.

    The stored ``eta_rms`` is used if the frames are exactly those of the batch.
    Frames without a height field are left out. Returns ``None`` if no frame has
    data or the computation is cancelled.
    """
    available = set(store.list_frames(batch))
    selected = [int(idx) for idx in frame_indices if int(idx) in available]
    if selected and set(selected) == available:
        stored = _stored_rms(store, batch)
        if stored is not None:
            return stored

    # Accumulate frame by frame so that no N×H×W stack is held in memory.
    sum_squares = None
    count = None
    for idx in selected:
        if is_cancelled():
            return None
        eta = np.asarray(store.read_frame(batch, idx), dtype=np.float64)
        if eta.ndim != 2 or eta.size <= 1:
            continue
        if sum_squares is None:
            sum_squares = np.zeros(eta.shape, dtype=np.float64)
            count = np.zeros(eta.shape, dtype=np.uint32)
        elif eta.shape != sum_squares.shape:
            raise ValueError(f"Frame {idx} has a different size from the other frames")
        valid = np.isfinite(eta)
        sum_squares[valid] += eta[valid] ** 2
        count[valid] += 1
    if count is None or not count.any():
        return None
    mean_squares = np.full(sum_squares.shape, np.nan)
    np.divide(sum_squares, count, out=mean_squares, where=count > 0)
    return np.sqrt(mean_squares)


def _stored_rms(store, batch: str) -> np.ndarray | None:
    try:
        rms = np.asarray(store.read_summary(batch, "eta_rms"), dtype=np.float64)
    except KeyError:
        return None
    return rms if rms.ndim == 2 and rms.size > 1 else None
