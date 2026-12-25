"""A run and another process work on the same project."""

from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.gui.controllers.session_controller import SessionController
from openfcd.io.annotation import load as load_annotation
from openfcd.io.auto_mask_store import AutoMaskStore
from openfcd.io.result import HDF5ResultStore
from openfcd.io.scene import SceneSpec, SceneType
from openfcd.io.store import FileSessionStore
from openfcd.pipeline import stages
from tests.checkerboard_project import write_checkerboard_project

SHAPE = (128, 160)


@pytest.fixture
def project_dir(tmp_path):
    return write_checkerboard_project(tmp_path, shape=SHAPE)


def _run(project_dir) -> None:
    args = ["run", str(project_dir), "--run-id", "r", "--workers", "1"]
    outcome = CliRunner().invoke(app, args)
    assert outcome.exit_code == 0, outcome.output


def _during_compute(monkeypatch, action) -> None:
    """Call ``action`` once, after the first frame of a run is done."""
    compute = stages.ComputeStage.run

    def run(self, ctx, cancel=None):
        pending = True
        for event in compute(self, ctx, cancel):
            yield event
            if pending and event.substage == "processing_frame":
                pending = False
                action()

    monkeypatch.setattr(stages.ComputeStage, "run", run)


def test_run_keeps_edits_saved_by_another_process(project_dir, monkeypatch) -> None:
    def edit() -> None:
        store = FileSessionStore.open(project_dir)
        store.annotation.dilate_cells = 7.5
        for scene_id in ("b", "a"):
            store.add_scene(
                SceneSpec(id=scene_id, name=scene_id, type=SceneType.RMS, frame_indices=[0])
            )
        store.save()

    _during_compute(monkeypatch, edit)
    _run(project_dir)

    store = FileSessionStore.open(project_dir)
    assert store.last_run_id == "r"
    assert store.annotation.dilate_cells == 7.5
    assert [scene.id for scene in store.scenes] == ["b", "a"]


def test_annotation_change_undone_after_a_flush_is_saved(project_dir) -> None:
    session = SessionController()
    session.open_project(project_dir)
    original = session.annotation.dilate_cells
    session.annotation.dilate_cells = 7.5
    session.flush_annotation_to_disk()
    session.annotation.dilate_cells = original
    session.save()
    saved = load_annotation(project_dir / "annotations/default.json")
    assert saved.dilate_cells == original


def _accept_masks(project_dir, run_id: str, column: int) -> None:
    store = AutoMaskStore(project_dir)
    names = [f"frame_{i:03d}.png" for i in range(3)]
    store.create_run(run_id, names, SHAPE)
    mask = np.zeros(SHAPE, dtype=bool)
    mask[50:70, column : column + 20] = True
    for name in names:
        store.write_frame(run_id, name, mask, visibility="present", source="sam2", confidence=1.0)
    store.mark_ready_to_accept(run_id, {})
    store.activate_run(run_id)


def test_run_uses_one_mask_version_throughout(project_dir, monkeypatch) -> None:
    store = FileSessionStore.open(project_dir)
    store.project.mask.mode = "auto"
    store.save()
    _accept_masks(project_dir, "masks-1", 40)
    fingerprint = store.config_fingerprint()

    _during_compute(monkeypatch, lambda: _accept_masks(project_dir, "masks-2", 90))
    _run(project_dir)

    with HDF5ResultStore.open(project_dir / "runs/r/results.h5") as results:
        used = {
            results.read_frame_attrs("default", i)["mask_run_id"]
            for i in results.list_frames("default")
        }
        assert results.read_batch_meta("default")["config_fingerprint"] == fingerprint
    assert used == {"masks-1"}
    store = FileSessionStore.open(project_dir)
    assert store.list_runs()[0]["config_fingerprint"] == fingerprint
    assert store.is_stale("r")


def test_run_without_accepted_masks_says_so(project_dir) -> None:
    store = FileSessionStore.open(project_dir)
    store.project.mask.mode = "auto"
    store.save()
    outcome = CliRunner().invoke(app, ["run", str(project_dir)])
    assert outcome.exit_code == 2
    assert "Pipeline error: Auto mask mode has no accepted active run" in outcome.output
