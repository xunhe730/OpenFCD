"""Exit status of scripts/compare_runs.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openfcd.io.result import HDF5ResultStore

SCRIPT = Path(__file__).parent.parent / "scripts" / "compare_runs.py"


def _write(path: Path, frame: float, mean: float | None) -> Path:
    with HDF5ResultStore.open(path, "w") as store:
        store.write_frame("default", 0, np.full((4, 4), frame), {"status": "ok"})
        if mean is not None:
            store.write_batch("default", {"eta_mean": np.full((4, 4), mean)}, {})
    return path


@pytest.mark.parametrize(
    ("candidate", "status"), [((1.0, 1.0), 0), ((2.0, 1.0), 2), ((1.0, 2.0), 2), ((1.0, None), 2)]
)
def test_exit_status_covers_frames_and_mean(tmp_path, candidate, status) -> None:
    baseline = _write(tmp_path / "a.h5", 1.0, 1.0)
    other = _write(tmp_path / "b.h5", *candidate)
    command = [sys.executable, SCRIPT, "--baseline", baseline, "--candidate", other]
    assert subprocess.run(command, capture_output=True).returncode == status
