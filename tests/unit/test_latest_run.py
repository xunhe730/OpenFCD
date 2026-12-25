"""Commands without ``--run`` use the most recent run that has results."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.store import FileSessionStore
from tests.checkerboard_project import write_checkerboard_project


def _add_run(project_dir: Path, run_id: str, *, mtime: int | None, status: str = "success") -> None:
    store = FileSessionStore.open(project_dir)
    store.record_run(run_id, {"run_id": run_id, "status": status})
    store.close()
    if mtime is not None:
        results = project_dir / "runs" / run_id / "results.h5"
        results.write_bytes(b"")
        os.utime(results, (mtime, mtime))


def test_latest_run_is_the_newest_one_with_results(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p").close()
    assert FileSessionStore.open(project_dir).latest_run_id() is None
    _add_run(project_dir, "b", mtime=100)
    _add_run(project_dir, "a", mtime=200)
    _add_run(project_dir, "z", mtime=None, status="error")
    assert FileSessionStore.open(project_dir).latest_run_id() == "a"


def test_project_runs_names_failed_runs(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p").close()
    _add_run(project_dir, "bad", mtime=None, status="error")
    _add_run(project_dir, "stopped", mtime=None, status="cancelled")
    output = CliRunner().invoke(app, ["project", "runs", str(project_dir)]).output
    assert "bad [ERROR]" in output
    assert "stopped [CANCELLED]" in output


@pytest.mark.parametrize("command", [["replay", "--json"], ["qc-summary"], ["sensitivity"]])
def test_default_run_skips_a_failed_run(tmp_path: Path, command: list[str]) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    runner = CliRunner()
    good = runner.invoke(app, ["run", str(project_dir), "--run-id", "a", "--workers", "1"])
    assert good.exit_code == 0, good.output
    bad = ["run", str(project_dir), "--run-id", "z", "--frames", "nothing*"]
    assert runner.invoke(app, bad).exit_code == 2

    outcome = runner.invoke(app, [command[0], str(project_dir), *command[1:]])
    assert outcome.exit_code == 0, outcome.output
    assert json.loads(outcome.stdout)["run_id"] == "a"
