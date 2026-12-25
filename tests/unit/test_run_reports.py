"""What ``openfcd run`` reports about failed frames, cancellation and output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from skimage.io import imsave
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.base import CancelledError, CancelToken
from openfcd.pipeline.runner import execute_run
from tests.checkerboard_project import checkerboard, write_checkerboard_project


def _add_frame_of_other_size(tmp_path: Path) -> None:
    """Replace the first frame, which then fails."""
    imsave(tmp_path / "frames/frame_000.png", checkerboard((64, 64)))


def test_run_names_failed_frames_and_the_result_file(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    _add_frame_of_other_size(tmp_path)
    outcome = CliRunner().invoke(app, ["run", str(project_dir), "--run-id", "r"])
    assert outcome.exit_code == 0, outcome.output
    assert "Frames without a result: 1 (frame_000.png)" in outcome.stderr
    assert f"Results: {project_dir / 'runs/r/results.h5'}" in outcome.stdout


def test_qc_commands_use_computed_frames(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    _add_frame_of_other_size(tmp_path)
    runner = CliRunner()
    assert runner.invoke(app, ["run", str(project_dir), "--run-id", "r"]).exit_code == 0

    summary = runner.invoke(app, ["qc-summary", str(project_dir), "--all"])
    assert json.loads(summary.stdout)["frames"] == [1, 2]
    default = runner.invoke(app, ["sensitivity", str(project_dir)])
    assert json.loads(default.stdout)["frame"] == 1
    failed = runner.invoke(app, ["sensitivity", str(project_dir), "--frame", "0"])
    assert failed.exit_code == 2
    assert "frame 0 has no height field" in failed.output


@pytest.mark.parametrize("workers", [1, 2])
def test_cancelled_compute_is_not_reported_as_finished(tmp_path: Path, workers: int) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=6)
    cancel = CancelToken()
    finished: list[str] = []

    def on_event(event) -> None:
        if event.kind == "finish":
            finished.append(event.stage)
        if event.stage == "compute" and event.kind == "progress":
            cancel.cancel()

    store = FileSessionStore.open(project_dir)
    with pytest.raises(CancelledError):
        execute_run(
            store,
            "r",
            settings=store.project.run,
            workers=workers,
            cancel=cancel,
            on_event=on_event,
        )
    assert finished == ["preprocess"]
    progress = json.loads((project_dir / "runs/r/progress.json").read_text())
    assert progress["status"] == "cancelled"


def test_cancelled_run_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def cancelled(*args, **kwargs):
        raise CancelledError("stop")

    monkeypatch.setattr("openfcd.cli.cmd_run.execute_run", cancelled)
    outcome = CliRunner().invoke(app, ["run", str(write_checkerboard_project(tmp_path))])
    assert outcome.exit_code == 1
    assert "Run cancelled" in outcome.stderr


def test_manifest_records_the_duration(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=1)
    assert CliRunner().invoke(app, ["run", str(project_dir), "--run-id", "r"]).exit_code == 0
    [manifest] = FileSessionStore.open(project_dir).list_runs()
    assert manifest["duration_s"] >= 0
