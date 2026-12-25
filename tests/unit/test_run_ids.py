"""Run IDs are plain folder names inside ``runs/``."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io import run_attach
from openfcd.io.run_attach import attach_run_results
from openfcd.io.store import FileSessionStore
from tests.checkerboard_project import write_checkerboard_project

BAD_IDS = ["", ".", "..", "../outside", "a/b", "a\\b"]


def _write_source_run(parent: Path, content: bytes = b"new") -> Path:
    source = parent / "source"
    source.mkdir()
    (source / "results.h5").write_bytes(content)
    return source


@pytest.mark.parametrize("run_id", BAD_IDS)
def test_record_run_rejects_paths(tmp_path: Path, run_id: str) -> None:
    store = FileSessionStore.new(tmp_path / "p.ofcd", "p")
    with pytest.raises(ValueError, match="Invalid run ID"):
        store.record_run(run_id, {})
    assert list((tmp_path / "p.ofcd/runs").iterdir()) == []


@pytest.mark.parametrize("run_id", [".", "..", "../..", "../images"])
def test_attach_rejects_paths_and_deletes_nothing(tmp_path: Path, run_id: str) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p").record_run("old", {})
    before = sorted(tmp_path.rglob("*"))
    source = _write_source_run(tmp_path)

    with pytest.raises(ValueError, match="Invalid run ID"):
        attach_run_results(project_dir, source, run_id=run_id, overwrite=True)
    assert set(before) <= set(tmp_path.rglob("*"))


@pytest.mark.parametrize("run_id", ["..", "../outside"])
def test_run_command_rejects_paths(tmp_path: Path, run_id: str) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    outcome = CliRunner().invoke(app, ["run", str(project_dir), "--run-id", run_id])
    assert outcome.exit_code == 2
    assert "Invalid run ID" in outcome.output
    assert not (project_dir / "outside").exists()
    assert not (project_dir / "results.h5").exists()


def test_failed_copy_keeps_the_attached_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p").record_run("run", {})
    (project_dir / "runs/run/results.h5").write_bytes(b"old")
    source = _write_source_run(tmp_path)

    def fail(source, destination, **kwargs):
        Path(destination).mkdir()
        raise OSError("disk full")

    monkeypatch.setattr(run_attach.shutil, "copytree", fail)
    with pytest.raises(OSError, match="disk full"):
        attach_run_results(project_dir, source, run_id="run", overwrite=True)
    assert (project_dir / "runs/run/results.h5").read_bytes() == b"old"
    assert [path.name for path in (project_dir / "runs").iterdir()] == ["run"]


def test_attach_accepts_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p")
    monkeypatch.chdir(_write_source_run(tmp_path))
    attached = attach_run_results(project_dir, ".")
    assert [run.run_id for run in attached] == ["source"]


def test_renamed_run_is_listed_under_its_new_id(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p")
    source = _write_source_run(tmp_path)
    (source / "manifest.yaml").write_text('{"run_id": "source"}')
    attach_run_results(project_dir, source, run_id="renamed")
    runs = FileSessionStore.open(project_dir).list_runs()
    assert [run["run_id"] for run in runs] == ["renamed"]


def test_read_only_store_refuses_to_change_runs(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    FileSessionStore.new(project_dir, "p").record_run("run", {})
    store = FileSessionStore.open(project_dir, read_only=True)
    with pytest.raises(RuntimeError, match="read-only"):
        store.record_run("other", {})
    with pytest.raises(RuntimeError, match="read-only"):
        store.delete_runs(["run"])
    assert (project_dir / "runs/run").is_dir()
    assert not (project_dir / "runs/other").exists()


def test_manifest_without_run_id_is_listed_under_its_folder_name(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    store = FileSessionStore.new(project_dir, "p")
    store.record_run("run", {})
    other = project_dir / "runs/other"
    other.mkdir()
    (other / "manifest.yaml").write_text("{}")
    assert store.is_stale("run") is False
    assert store.is_stale("other") is True

    outcome = CliRunner().invoke(app, ["project", "runs", str(project_dir)])
    assert outcome.exit_code == 0, outcome.output
    assert "other [STALE]" in outcome.output
