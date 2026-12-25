"""A run replaces an earlier result only once it is complete."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from skimage.io import imsave
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore
from openfcd.pipeline import stages
from openfcd.pipeline.base import CancelledError
from tests.checkerboard_project import checkerboard, write_checkerboard_project


def _run(project_dir: Path, run_id: str = "r"):
    return CliRunner().invoke(app, ["run", str(project_dir), "--run-id", run_id])


def test_exception_while_writing_keeps_the_previous_file(tmp_path: Path) -> None:
    path = tmp_path / "results.h5"
    with HDF5ResultStore.open(path, "w") as store:
        store.write_frame("default", 0, np.ones((4, 4)), {"status": "ok"})
    before = path.read_bytes()

    with pytest.raises(RuntimeError, match="interrupted"):
        with HDF5ResultStore.open(path, "w") as store:
            store.write_frame("default", 0, np.zeros((4, 4)), {"status": "ok"})
            raise RuntimeError("interrupted")

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("error", "exit_code", "status"),
    [(RuntimeError("disk full"), 2, "error"), (CancelledError("stop"), 1, "cancelled")],
)
def test_unfinished_run_keeps_the_previous_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, exit_code: int, status: str
) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    assert _run(project_dir).exit_code == 0
    run_dir = project_dir / "runs/r"
    results = (run_dir / "results.h5").read_bytes()
    manifest = (run_dir / "manifest.yaml").read_bytes()

    def fail(self, ctx, cancel=None):
        ctx["result_store"].write_frame("default", 0, np.zeros((4, 4)), {"status": "ok"})
        raise error
        yield

    monkeypatch.setattr(stages.PostprocessStage, "run", fail)
    assert _run(project_dir).exit_code == exit_code
    assert (run_dir / "results.h5").read_bytes() == results
    assert (run_dir / "manifest.yaml").read_bytes() == manifest
    assert not (run_dir / "results.h5.tmp").exists()

    assert _run(project_dir, "new").exit_code == exit_code
    assert not (project_dir / "runs/new/results.h5").exists()
    assert json.loads((project_dir / "runs/new/manifest.yaml").read_text())["status"] == status


def test_failing_close_still_drops_the_temporary_file(tmp_path: Path) -> None:
    class FullDisk:
        def close(self) -> None:
            raise OSError("disk full")

    store = HDF5ResultStore.open(tmp_path / "results.h5", "w")
    store._file.close()
    store._file = FullDisk()
    with pytest.raises(OSError, match="disk full"):
        store.close()
    store.discard()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("workers", ["1", "2"])
def test_run_without_a_single_result_is_an_error(tmp_path: Path, workers: str) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    assert _run(project_dir).exit_code == 0
    before = (project_dir / "runs/r/results.h5").read_bytes()
    for path in (tmp_path / "frames").glob("frame_*.png"):
        imsave(path, checkerboard((64, 64)))

    args = ["run", str(project_dir), "--run-id", "r", "--workers", workers]
    outcome = CliRunner().invoke(app, args)
    assert outcome.exit_code == 2
    assert "No frame could be processed. First error: shape_mismatch" in outcome.output
    assert (project_dir / "runs/r/results.h5").read_bytes() == before


def test_noise_floor_passes_on_the_exit_code_of_a_cancelled_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = write_checkerboard_project(tmp_path)

    def cancel_run(self, ctx, cancel=None):
        raise CancelledError("stop")
        yield

    monkeypatch.setattr(stages.ComputeStage, "run", cancel_run)
    outcome = CliRunner().invoke(app, ["noise-floor", str(project_dir)])
    assert outcome.exit_code == 1
    assert "Noise-floor error" not in outcome.output


def test_selection_without_frames_is_an_error(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    assert _run(project_dir).exit_code == 0
    before = (project_dir / "runs/r/results.h5").read_bytes()

    args = ["run", str(project_dir), "--run-id", "r", "--frames", "90:99"]
    outcome = CliRunner().invoke(app, args)
    assert outcome.exit_code == 2
    assert "No frames to process" in outcome.output
    assert (project_dir / "runs/r/results.h5").read_bytes() == before


def test_run_leaves_the_project_settings_alone(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    before = (project_dir / "project.yaml").read_bytes()
    fingerprint = FileSessionStore.open(project_dir).config_fingerprint()
    assert _run(project_dir).exit_code == 0
    assert (project_dir / "project.yaml").read_bytes() == before
    store = FileSessionStore.open(project_dir)
    assert store.config_fingerprint() == fingerprint
    assert not store.is_stale("r")
    with HDF5ResultStore.open(project_dir / "runs/r/results.h5", "r") as results:
        assert results.read_batch_meta("default")["config_fingerprint"] == fingerprint
