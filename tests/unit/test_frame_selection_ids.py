"""A run of selected frames keeps their positions in the sequence as frame IDs."""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.stages.preprocess import _filter_frames
from tests.checkerboard_project import write_checkerboard_project


def _run(project_dir: Path, *options: str) -> dict[int, str]:
    outcome = CliRunner().invoke(app, ["run", str(project_dir), "--run-id", "r", *options])
    assert outcome.exit_code == 0, outcome.output
    with h5py.File(project_dir / "runs/r/results.h5", "r") as f:
        frames = f["batches/default/frames"]
        return {int(key): Path(frames[key].attrs["frame_path"]).name for key in frames}


@pytest.mark.parametrize("workers", ["1", "2"])
@pytest.mark.parametrize("selection", ["2:4", "frame_00[23].png"])
def test_selected_frames_keep_their_ids(tmp_path: Path, selection: str, workers: str) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=5)
    frames = _run(project_dir, "--frames", selection, "--workers", workers)
    assert frames == {2: "frame_002.png", 3: "frame_003.png"}


def test_disabled_frames_are_skipped(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=4)
    store = FileSessionStore.open(project_dir)
    store.project.data.disabled_frame_indices = [1]
    store.save()
    store.close()
    assert sorted(_run(project_dir)) == [0, 2, 3]
    assert sorted(_run(project_dir, "--frames", "1:3")) == [2]


@pytest.mark.parametrize("selection", ["0:abc", "0:10:2", "a:"])
def test_invalid_ranges_are_rejected(selection: str) -> None:
    with pytest.raises(ValueError, match="use START:END"):
        _filter_frames([Path("a.png")], selection)
