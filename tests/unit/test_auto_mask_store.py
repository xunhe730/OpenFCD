from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from openfcd.io.auto_mask_store import AutoMaskStore


def _complete_run(store: AutoMaskStore, run_id: str = "run-001") -> None:
    store.create_run(
        run_id,
        ["Img000001.png", "Img000002.png"],
        (8, 10),
        manifest={
            "frames_dir": "/data/frames",
            "anchors": ["Img000001.png"],
            "checkpoint": "sam2.pt",
        },
    )
    mask = np.zeros((8, 10), dtype=bool)
    mask[2:6, 3:8] = True
    store.write_frame(
        run_id,
        "Img000001.png",
        mask,
        visibility="present",
        source="manual_anchor",
        confidence=1.0,
    )
    store.write_frame(
        run_id,
        "Img000002.png",
        mask,
        visibility="partial",
        source="sam2",
        confidence=0.75,
    )


def test_layout_random_access_and_compressed_boolean_masks(tmp_path: Path) -> None:
    store = AutoMaskStore(tmp_path / "project.ofcd")
    workflow = store.initialize_workflow({"status": "annotating"})
    _complete_run(store)

    assert workflow["status"] == "annotating"
    assert store.workflow_path.exists()
    run_dir = store.runs_dir / "run-001"
    assert {path.name for path in run_dir.iterdir() if not path.name.startswith("._")} == {
        "manifest.json",
        "masks.h5",
        "qc.json",
    }

    frame = store.read_frame("run-001", "Img000002.png", expected_shape=(8, 10))
    assert frame.visibility == "partial"
    assert frame.source == "sam2"
    assert frame.confidence == pytest.approx(0.75)
    assert frame.robot_mask.dtype == np.bool_
    assert frame.robot_mask[3, 4]
    assert not frame.accepted

    with h5py.File(run_dir / "masks.h5", "r") as handle:
        assert handle["robot_mask"].dtype == np.dtype(bool)
        assert handle["robot_mask"].compression == "gzip"
        assert handle["robot_mask"].chunks == (1, 8, 10)
        assert list(handle["frame_name"].asstr()[:]) == [
            "Img000001.png",
            "Img000002.png",
        ]


def test_candidate_and_incomplete_runs_cannot_activate(tmp_path: Path) -> None:
    store = AutoMaskStore(tmp_path / "project.ofcd")
    _complete_run(store)

    with pytest.raises(RuntimeError, match="status incomplete"):
        store.activate_run("run-001")

    store.finalize_run("run-001", {"hard_failures": 0}, status="candidate")
    with pytest.raises(RuntimeError, match="status candidate"):
        store.activate_run("run-001")
    assert store.load_active() is None


def test_ready_run_activates_atomically_and_marks_frames_accepted(tmp_path: Path) -> None:
    store = AutoMaskStore(tmp_path / "project.ofcd")
    _complete_run(store)
    store.mark_ready_to_accept("run-001", {"hard_failures": 0, "frames": []})
    store.activate_run("run-001")

    assert store.load_active()["run_id"] == "run-001"
    assert store.load_manifest("run-001")["status"] == "accepted"
    assert store.read_frame("run-001", "Img000001.png").accepted
    assert store.read_frame("run-001", "Img000002.png").accepted

    active = json.loads(store.active_path.read_text(encoding="utf-8"))
    assert active["schema_version"] == 1
    assert not list(store.root.glob(".active.json.*.tmp"))

    # Activation is idempotent once the same accepted run is active.
    store.activate_run("run-001")


def test_shape_visibility_and_completion_validation(tmp_path: Path) -> None:
    store = AutoMaskStore(tmp_path / "project.ofcd")
    store.create_run("run-001", ["a.png", "b.png"], (4, 5))

    with pytest.raises(ValueError, match="does not match"):
        store.write_frame(
            "run-001",
            "a.png",
            np.zeros((5, 4), dtype=bool),
            visibility="present",
            source="sam2",
            confidence=0.8,
        )

    nonempty = np.ones((4, 5), dtype=bool)
    with pytest.raises(ValueError, match="must have an empty"):
        store.write_frame(
            "run-001",
            "a.png",
            nonempty,
            visibility="absent",
            source="manual_override",
            confidence=1.0,
        )

    empty = np.zeros((4, 5), dtype=bool)
    store.write_frame(
        "run-001",
        "a.png",
        empty,
        visibility="absent",
        source="manual_override",
        confidence=1.0,
    )
    with pytest.raises(RuntimeError, match="unwritten frames"):
        store.mark_ready_to_accept("run-001", {"hard_failures": 0})
    with pytest.raises(ValueError, match="stored shape"):
        store.read_frame("run-001", "a.png", expected_shape=(5, 4))


def test_manifest_reserved_fields_and_path_traversal_are_rejected(tmp_path: Path) -> None:
    store = AutoMaskStore(tmp_path / "project.ofcd")
    with pytest.raises(ValueError, match="run_id"):
        store.create_run("../escape", ["a.png"], (2, 2))
    with pytest.raises(ValueError, match="reserved fields"):
        store.create_run(
            "valid-run",
            ["a.png"],
            (2, 2),
            manifest={"status": "accepted"},
        )
    assert not (store.runs_dir / "valid-run").exists()
