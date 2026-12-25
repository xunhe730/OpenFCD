from __future__ import annotations

from pathlib import Path

import pytest

from openfcd.io.store import FileSessionStore


def _record(store: FileSessionStore, run_id: str) -> Path:
    store.record_run(run_id, {"status": "success"})
    run_dir = store._dir / "runs" / run_id
    (run_dir / "results.h5").write_bytes(b"result")
    return run_dir


def test_delete_runs_removes_selected_directories_and_repairs_last_run(tmp_path: Path) -> None:
    store = FileSessionStore.new(tmp_path / "project.ofcd", "project")
    run_a = _record(store, "run-a")
    run_b = _record(store, "run-b")
    run_c = _record(store, "run-c")

    deleted = store.delete_runs(["run-b", "run-c"])

    assert deleted == ["run-b", "run-c"]
    assert run_a.is_dir()
    assert not run_b.exists()
    assert not run_c.exists()
    assert store.last_run_id == "run-a"

    reopened = FileSessionStore.open(store._dir)
    assert reopened.last_run_id == "run-a"
    reopened.close()
    store.close()


def test_delete_runs_rejects_path_traversal(tmp_path: Path) -> None:
    store = FileSessionStore.new(tmp_path / "project.ofcd", "project")
    _record(store, "run-a")

    with pytest.raises(ValueError, match="Invalid run ID"):
        store.delete_runs(["../outside"])

    assert (store._dir / "runs" / "run-a").is_dir()
    store.close()


def test_delete_runs_ignores_unknown_run_without_deleting_unmanaged_folder(
    tmp_path: Path,
) -> None:
    store = FileSessionStore.new(tmp_path / "project.ofcd", "project")
    _record(store, "run-a")
    unmanaged = store._dir / "runs" / "scratch"
    unmanaged.mkdir()
    (unmanaged / "notes.txt").write_text("keep")

    deleted = store.delete_runs(["scratch"])

    assert deleted == []
    assert unmanaged.is_dir()
    store.close()
