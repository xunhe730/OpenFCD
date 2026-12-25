"""Memory limit and file handling of the run result loader."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openfcd.gui.controllers import run_result_loader
from openfcd.gui.controllers.run_result_loader import RunResultLoader
from openfcd.io.result import HDF5ResultStore

FRAMES = [Path(f"frame_{i}.png") for i in range(4)]


@pytest.fixture
def project_dir(tmp_path):
    """A project whose run has float32 results for frames 1 and 2 of four."""
    run_dir = tmp_path / "runs" / "r"
    run_dir.mkdir(parents=True)
    with HDF5ResultStore.open(run_dir / "results.h5", "w", storage_dtype="float32") as store:
        for i in (1, 2):
            attrs = {"status": "ok", "frame_path": FRAMES[i].name}
            store.write_frame("default", i, np.full((8, 8), float(i)), attrs)
    return tmp_path


def test_frames_are_loaded_once_in_their_stored_type(project_dir) -> None:
    bundle = RunResultLoader().load(project_dir, "r", FRAMES)

    assert bundle.eta_frames.dtype == np.float32
    assert np.isnan(bundle.eta_frames[[0, 3]]).all()
    assert sorted(bundle.frame_index_to_eta) == [1, 2]
    for index, eta in bundle.frame_index_to_eta.items():
        assert np.all(eta == index)
        assert np.shares_memory(eta, bundle.eta_frames)


@pytest.mark.parametrize(("spare", "loaded"), [(0, True), (-1, False)])
def test_memory_limit_counts_the_whole_stack(project_dir, monkeypatch, spare, loaded) -> None:
    stack_bytes = len(FRAMES) * 8 * 8 * 4
    monkeypatch.setattr(run_result_loader, "_PER_RUN_GUARD_BYTES", stack_bytes + spare)
    bundle = RunResultLoader().load(project_dir, "r", FRAMES)
    assert (bundle.eta_frames is not None) is loaded


def test_results_are_closed_after_a_read_error(project_dir, monkeypatch) -> None:
    def fail(self, batch):
        raise OSError("damaged file")

    closed = []
    close = HDF5ResultStore.close
    monkeypatch.setattr(HDF5ResultStore, "list_frames", fail)
    monkeypatch.setattr(HDF5ResultStore, "close", lambda self: (closed.append(True), close(self)))
    scenes = [SimpleNamespace(id="s", frame_indices=[0])]

    assert RunResultLoader().compute_missing_counts(project_dir, "r", scenes) == {}
    assert closed == [True]
