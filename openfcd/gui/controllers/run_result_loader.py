"""Load run results from ``results.h5`` for the main window.

This module must not import Qt.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_log = logging.getLogger(__name__)

# Limit on the memory for the η frames of a run. η arrays are full-frame, with
# NaN outside the ROI; at 3712×5568 float32 (83 MB) the limit admits 48 frames.
# Above it ``load`` reads only the eta_mean summary.
_PER_RUN_GUARD_BYTES = 4_000_000_000


@dataclass(frozen=True)
class RunResultBundle:
    """η arrays (mm) loaded from one run's ``results.h5``.

    ``eta_frames`` follows the requested frame list, with NaN for frames without
    a result. ``frame_index_to_eta`` maps positions in that list to its frames
    that have a result.
    """

    run_id: str
    eta_frames: np.ndarray | None = None  # (N, H, W) or None
    eta_mean: np.ndarray | None = None  # (H, W) or None
    frame_index_to_eta: dict[int, np.ndarray] = field(default_factory=dict)


def has_results(project_path: Path | None, run_id: str | None) -> bool:
    """Return whether the run has a ``results.h5``."""
    if project_path is None or not run_id:
        return False
    return (project_path / "runs" / run_id / "results.h5").is_file()


def latest_run_with_results(project_path: Path | None) -> str | None:
    """Return the run whose ``results.h5`` was written last, or None.

    Run names do not sort by age: ``run-latest`` sorts after every dated run.
    """
    if project_path is None:
        return None
    files = list((project_path / "runs").glob("*/results.h5"))
    if not files:
        return None
    return max(files, key=lambda path: path.stat().st_mtime_ns).parent.name


@contextmanager
def _open_batch(project_path: Path | None, run_id: str) -> Iterator[tuple | None]:
    """Yield the result store and batch name of a run, or None without results.

    This is the batch ``default``, which all runs write, or else the first one.
    """
    from openfcd.io.result import HDF5ResultStore

    path = project_path / "runs" / run_id / "results.h5" if project_path else None
    if path is None or not path.exists():
        yield None
        return
    store = HDF5ResultStore.open(path, "r")
    try:
        batches = store.list_batches()
        batch = "default" if "default" in batches else next(iter(batches), None)
        yield (store, batch) if batch else None
    finally:
        store.close()


class RunResultLoader:
    """Translate ``results.h5`` archives into ``RunResultBundle`` objects."""

    def load(
        self,
        project_path: Path | None,
        run_id: str,
        frame_paths: Sequence[Path],
        *,
        load_summary: bool = True,
        load_frame_cache: bool = True,
    ) -> RunResultBundle | None:
        """Load the results of run ``run_id``.

        Return None if there is no ``results.h5`` or it holds no batch or cannot
        be read.
        """
        eta_mean: np.ndarray | None = None
        eta_frames: np.ndarray | None = None
        loaded: list[int] = []
        try:
            with _open_batch(project_path, run_id) as opened:
                if opened is None:
                    return None
                store, batch = opened
                if load_summary:
                    try:
                        eta_mean = np.asarray(store.read_summary(batch, "eta_mean"))
                    except KeyError:
                        pass  # a run without a successful frame has no summary
                if load_frame_cache:
                    eta_frames, loaded = self._read_frames(store, batch, frame_paths)
        except Exception:
            _log.exception("Failed to load results of run %s", run_id)
            if eta_mean is None:
                return None
        return RunResultBundle(
            run_id=run_id,
            eta_frames=eta_frames,
            eta_mean=eta_mean,
            frame_index_to_eta={i: eta_frames[i] for i in loaded},
        )

    @staticmethod
    def _read_frames(
        store, batch: str, frame_paths: Sequence[Path]
    ) -> tuple[np.ndarray | None, list[int]]:
        """Return the η stack of ``frame_paths`` and the positions that have a result.

        The stack is None if no listed frame has one or if it would exceed the
        memory limit. Frames are matched by file name.
        """
        positions = {path.name: i for i, path in enumerate(frame_paths)}
        stack: np.ndarray | None = None
        loaded: list[int] = []
        for frame_id in store.list_frames(batch):
            attrs = store.read_frame_attrs(batch, frame_id)
            index = positions.get(Path(str(attrs.get("frame_path", ""))).name)
            if index is None or attrs.get("status", "ok") != "ok":
                continue
            eta = store.read_frame(batch, frame_id)
            if stack is None:
                if eta.nbytes * len(frame_paths) > _PER_RUN_GUARD_BYTES:
                    return None, []
                stack = np.full((len(frame_paths), *eta.shape), np.nan, dtype=eta.dtype)
            if eta.shape == stack.shape[1:] and not np.isnan(eta).all():
                stack[index] = eta
                loaded.append(index)
        return stack, loaded

    def list_frame_indices(self, project_path: Path | None, run_id: str) -> list[int]:
        """Return the stored frame IDs, including failed frames, without reading η."""
        try:
            with _open_batch(project_path, run_id) as opened:
                if opened is None:
                    return []
                store, batch = opened
                return list(store.list_frames(batch))
        except Exception:
            _log.exception("Failed to list the result frames of run %s", run_id)
            return []

    def compute_missing_counts(
        self, project_path: Path | None, run_id: str, scenes
    ) -> dict[str, int]:
        """Map scene ID to its number of missing frames, omitting complete scenes.

        Return an empty dict if there are no readable results.
        """
        available = set(self.list_frame_indices(project_path, run_id))
        if not available:
            return {}
        missing = {
            spec.id: sum(1 for index in spec.frame_indices if index not in available)
            for spec in scenes
        }
        return {scene_id: count for scene_id, count in missing.items() if count}
