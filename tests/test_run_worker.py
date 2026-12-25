"""Outcome signals of a background run."""

from __future__ import annotations

import pytest

from openfcd.gui.controllers.run_controller import _RunWorker
from openfcd.io.store import FileSessionStore
from openfcd.pipeline import stages
from openfcd.pipeline.base import CancelledError
from openfcd.pipeline.runner import PipelineRunner
from tests.checkerboard_project import write_checkerboard_project


def _run(worker: _RunWorker) -> list[tuple[str, str]]:
    outcomes: list[tuple[str, str]] = []
    worker.run_finished.connect(lambda run_id: outcomes.append(("finished", run_id)))
    worker.run_failed.connect(lambda error: outcomes.append(("failed", error)))
    worker.run()
    return outcomes


@pytest.fixture
def project_dir(qapp, tmp_path):
    return write_checkerboard_project(tmp_path, n_frames=1)


def _status(project_dir) -> str:
    return FileSessionStore.open(project_dir).list_runs()[-1]["status"]


def test_successful_run_is_reported_once(project_dir) -> None:
    assert _run(_RunWorker(project_dir)) == [("finished", "run-latest")]
    assert _status(project_dir) == "success"


def test_failed_run_is_reported_once(project_dir, monkeypatch) -> None:
    def fail(self, ctx, cancel=None):
        raise ValueError("bad frame")

    monkeypatch.setattr(PipelineRunner, "iter", fail)
    assert _run(_RunWorker(project_dir)) == [("failed", "bad frame")]
    assert _status(project_dir) == "error"


def test_unreadable_project_is_reported_once(project_dir) -> None:
    (project_dir / "project.yaml").unlink()
    outcomes = _run(_RunWorker(project_dir))
    assert [kind for kind, _ in outcomes] == ["failed"]


def test_cancel_before_the_thread_starts_is_kept(project_dir) -> None:
    worker = _RunWorker(project_dir)
    worker.cancel()
    assert _run(worker) == [("failed", "Run cancelled")]
    assert _status(project_dir) == "cancelled"


@pytest.mark.parametrize(
    ("error", "message"),
    [(RuntimeError("disk full"), "disk full"), (CancelledError("stop"), "Run cancelled")],
)
def test_unfinished_run_keeps_the_previous_result(project_dir, monkeypatch, error, message) -> None:
    _run(_RunWorker(project_dir))
    run_dir = project_dir / "runs/run-latest"
    (run_dir / "frame_000000_qc.png").write_bytes(b"figure")
    kept = ["results.h5", "manifest.yaml", "frame_000000_qc.png"]
    before = [(run_dir / name).read_bytes() for name in kept]

    def fail(self, ctx, cancel=None):
        raise error
        yield

    monkeypatch.setattr(stages.PostprocessStage, "run", fail)
    assert _run(_RunWorker(project_dir)) == [("failed", message)]
    assert [(run_dir / name).read_bytes() for name in kept] == before
    assert not (run_dir / "results.h5.tmp").exists()


def test_unfinished_first_run_publishes_no_result(project_dir, monkeypatch) -> None:
    def fail(self, ctx, cancel=None):
        raise RuntimeError("disk full")
        yield

    monkeypatch.setattr(stages.PostprocessStage, "run", fail)
    _run(_RunWorker(project_dir))
    assert not (project_dir / "runs/run-latest/results.h5").exists()
    assert _status(project_dir) == "error"


def test_new_result_removes_the_qc_output_of_the_previous_one(project_dir) -> None:
    _run(_RunWorker(project_dir))
    run_dir = project_dir / "runs/run-latest"
    (run_dir / "qc").mkdir()
    derived = [run_dir / "frame_000000_qc.png", run_dir / "qc/frame_000000_qc.png"]
    note = run_dir / "notes.txt"
    for path in (*derived, note):
        path.write_bytes(b"old")

    _run(_RunWorker(project_dir))
    assert not any(path.exists() for path in derived)
    assert note.exists()


def test_cancelling_after_the_results_are_in_place_has_no_effect(project_dir) -> None:
    worker = _RunWorker(project_dir)
    worker.stage_event.connect(
        lambda event: (
            worker.cancel() if event.stage == "postprocess" and event.progress == 1.0 else None
        )
    )
    assert _run(worker) == [("finished", "run-latest")]
    assert _status(project_dir) == "success"
