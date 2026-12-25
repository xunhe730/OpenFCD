"""Selection of the number of frame workers."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from openfcd.io.annotation import AnnotationSchema
    from openfcd.io.project import ProjectModel


@dataclass(frozen=True)
class WorkerSelection:
    """Number of concurrent frames and how it was chosen.

    ``mode`` is ``"explicit"``, ``"calibrated"`` or ``"heuristic"``.
    """

    workers: int
    mode: str
    profile_path: str | None = None


def _resolve_default_workers() -> int:
    """Return the default frame worker count.

    ``OPENFCD_FORCE_SERIAL=1`` forces 1. macOS uses the number of performance
    cores, to avoid scheduling onto efficiency cores. Elsewhere, or if that
    query fails, it is one less than the logical CPU count, at most 6: each
    frame holds several full-resolution float64 fields, so one worker per
    logical CPU can saturate memory bandwidth and oversubscribe native threads.
    """
    if os.environ.get("OPENFCD_FORCE_SERIAL", "") == "1":
        return 1
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                text=True,
                timeout=1.0,
            ).strip()
            n = int(out)
            if n > 0:
                return n
        except (
            subprocess.SubprocessError,
            ValueError,
            OSError,
            FileNotFoundError,
            PermissionError,
        ):
            pass
    return min(6, max(1, (os.cpu_count() or 2) - 1))


def resolve_compute_workers(requested: int | None, frame_count: int) -> int:
    """Return how many frames to compute concurrently.

    ``None`` or a negative value selects automatically; 0 and 1 request serial
    execution. The result never exceeds ``frame_count``. HDF5 writing stays
    ordered and single-threaded regardless.
    """
    if frame_count <= 1:
        return 1
    if requested is None or requested < 0:
        wanted = _resolve_default_workers()
    else:
        wanted = int(requested)
    return max(1, min(wanted, frame_count))


def resolve_worker_selection(
    requested: int | None,
    frame_count: int,
    *,
    project_dir: str | Path | None = None,
    project: ProjectModel | None = None,
    annotation: AnnotationSchema | None = None,
    reference: np.ndarray | None = None,
) -> WorkerSelection:
    """Choose a worker count, preferring a measured profile over the heuristic.

    An explicit ``requested`` value always wins. Otherwise a project profile
    written by ``openfcd benchmark`` is used if it matches this machine and the
    current inputs; a missing, corrupt or stale profile is ignored.
    """
    if requested is not None and requested >= 0:
        return WorkerSelection(resolve_compute_workers(requested, frame_count), "explicit")
    if project_dir and project is not None and reference is not None:
        try:
            from openfcd.performance import load_verified_worker_profile, source_signature

            profile = load_verified_worker_profile(
                project_dir, source_signature(project, annotation, reference, project_dir)
            )
        except (OSError, ValueError, TypeError):
            # A performance hint must never make a valid scientific run fail.
            profile = None
        if profile is not None:
            chosen = max(1, min(int(profile["selected_workers"]), frame_count))
            return WorkerSelection(
                chosen,
                "calibrated",
                str(Path(project_dir) / "performance" / f"cpu-worker-{profile['machine_id']}.json"),
            )
    return WorkerSelection(resolve_compute_workers(requested, frame_count), "heuristic")
