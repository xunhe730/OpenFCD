"""The configuration fingerprint follows the mask that the pipeline uses."""

from __future__ import annotations

import json
from pathlib import Path

from openfcd.io.fingerprint import compute_fingerprint
from openfcd.io.project import ProjectModel
from openfcd.io.store import FileSessionStore


def _activate(project_dir: Path, run_id: str) -> None:
    folder = project_dir / "annotations/auto_mask"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "active.json").write_text(json.dumps({"schema_version": 1, "run_id": run_id}))


def test_manual_mode_keeps_the_fingerprint_of_existing_runs(tmp_path: Path) -> None:
    project = ProjectModel(
        name="p",
        created="2026-01-01T00:00:00+00:00",
        geometry={"pattern_period_mm": 1.2, "optical_stack": {"preset": "custom", "layers": []}},
        data={"frames_dir": "frames"},
    )
    expected = "e6b494451bc964412f69298e92754e8860a18618662b605da743339dda318ea7"
    assert compute_fingerprint(project) == expected
    _activate(tmp_path, "masks-1")
    assert compute_fingerprint(project, None, tmp_path) == expected


def test_run_becomes_stale_with_mask_mode_and_active_mask(tmp_path: Path) -> None:
    project_dir = tmp_path / "p.ofcd"
    store = FileSessionStore.new(project_dir, "p")
    store.record_run("manual", {})

    store.project.mask.mode = "auto"
    assert store.is_stale("manual")

    _activate(project_dir, "masks-1")
    store.record_run("auto", {})
    assert not store.is_stale("auto")

    _activate(project_dir, "masks-2")
    assert store.is_stale("auto")

    store.project.mask.mode = "manual"
    assert not store.is_stale("manual")
