"""Invalid input ends a command with one clear line, not a traceback."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.core.reference_candidates import write_candidate
from openfcd.io.store import FileSessionStore
from tests.checkerboard_project import checkerboard, write_checkerboard_project


@pytest.mark.parametrize(
    "command",
    [
        ["open"],
        ["run"],
        ["replay"],
        ["benchmark"],
        ["postprocess"],
        ["project", "info"],
        ["project", "runs"],
        ["project", "fingerprint"],
    ],
)
def test_missing_project(tmp_path: Path, command: list[str]) -> None:
    outcome = CliRunner().invoke(app, [*command, str(tmp_path / "none.ofcd")])
    assert outcome.exit_code == 2
    assert isinstance(outcome.exception, SystemExit)
    assert "Not an OpenFCD project" in outcome.output


def test_broken_project_file(tmp_path: Path) -> None:
    (tmp_path / "project.yaml").write_text("name: [unclosed\n")
    outcome = CliRunner().invoke(app, ["open", str(tmp_path)])
    assert outcome.exit_code == 2
    assert outcome.output.startswith("Error: Invalid YAML")


def test_validate_names_optics_that_cannot_be_run(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    runner = CliRunner()
    assert "cannot be run" not in runner.invoke(app, ["validate", str(project_dir)]).output
    store = FileSessionStore.open(project_dir)
    store.project.geometry.optical_stack.layers = []
    store.save()
    outcome = runner.invoke(app, ["validate", str(project_dir)])
    assert outcome.exit_code == 0
    assert "layers must not be empty" in outcome.output


def test_postprocess_accepts_options_after_the_project(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    outcome = CliRunner().invoke(app, ["postprocess", str(project_dir), "--run", "r"])
    assert outcome.exit_code == 0, outcome.output
    assert "nothing to postprocess" in outcome.output


@pytest.mark.parametrize("candidate_id", ["", ".", "../../outside", "/outside"])
def test_candidate_ids_stay_inside_the_project(tmp_path: Path, candidate_id: str) -> None:
    project_dir = tmp_path / "a" / "p.ofcd"
    project_dir.mkdir(parents=True)
    with pytest.raises(ValueError, match="Invalid reference candidate ID"):
        write_candidate(
            project_dir,
            candidate_id=candidate_id,
            label="x",
            kind="imported",
            array=checkerboard((8, 8)),
            mask=None,
            graph={},
        )
    assert [path.name for path in tmp_path.rglob("*")] == ["a", "p.ofcd"]
