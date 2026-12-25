from __future__ import annotations

import numpy as np
import pytest

from openfcd.io.annotation import AnnotationSchema, PolygonData
from openfcd.io.auto_mask_store import AutoMaskStore
from openfcd.pipeline.robot_mask import (
    fit_auto_mask_for_compute,
    resolve_robot_mask_for_frame,
)


def test_manual_mode_rasterizes_polygon() -> None:
    ann = AnnotationSchema(
        frame_polygons={"f.png": [PolygonData(vertices=[[1, 1], [1, 3], [3, 3], [3, 1]])]}
    )
    result = resolve_robot_mask_for_frame(None, ann, "f.png", (5, 5))
    assert result.source == "manual"
    assert result.mask[2, 2]


def test_auto_mode_reads_only_accepted_active_run(tmp_path) -> None:
    project = tmp_path / "p.ofcd"
    store = AutoMaskStore(project)
    store.create_run("r1", ["f.png"], (4, 4))
    mask = np.zeros((4, 4), dtype=bool)
    mask[1:3, 1:3] = True
    store.write_frame("r1", "f.png", mask, visibility="present", source="sam2", confidence=0.8)
    store.mark_ready_to_accept("r1", {"failure_count": 0})
    store.activate_run("r1")

    result = resolve_robot_mask_for_frame(
        project, AnnotationSchema(), "f.png", (4, 4), mask_mode="auto"
    )
    assert result.run_id == "r1"
    assert np.array_equal(result.mask, mask)


def test_auto_mode_applies_accepted_run_box_contract(tmp_path) -> None:
    project = tmp_path / "box.ofcd"
    store = AutoMaskStore(project)
    store.create_run(
        "box-run",
        ["f.png"],
        (20, 30),
        manifest={"fit": {"mode": "box", "box_method": "min_area_rect"}},
    )
    raw = np.zeros((20, 30), dtype=bool)
    raw[5:15, 8:22] = True
    raw[5:10, 8:12] = False
    store.write_frame(
        "box-run",
        "f.png",
        raw,
        visibility="present",
        source="sam2",
        confidence=0.9,
    )
    store.mark_ready_to_accept("box-run", {"hard_failures": 0})
    store.activate_run("box-run")

    result = resolve_robot_mask_for_frame(
        project,
        AnnotationSchema(),
        "f.png",
        raw.shape,
        mask_mode="auto",
    )

    assert result.auxiliary_polygon is not None
    assert result.auxiliary_polygon.shape == (4, 2)
    assert result.mask.sum() > raw.sum()
    assert np.all(result.mask[raw])


def test_box_fit_becomes_the_real_fcd_mask() -> None:
    raw = np.zeros((30, 40), dtype=bool)
    raw[10:20, 12:28] = True
    raw[10:15, 12:16] = False

    fitted, polygon = fit_auto_mask_for_compute(
        raw,
        fit_mode="box",
        box_method="min_area_rect",
    )

    assert polygon is not None
    assert polygon.shape == (4, 2)
    assert fitted.sum() > raw.sum()
    assert np.all(fitted[raw])


def test_box_fit_covers_every_pixel_of_the_mask() -> None:
    rng = np.random.default_rng(0)
    for _ in range(200):
        raw = np.zeros((40, 40), dtype=bool)
        raw[tuple(rng.integers(5, 35, size=(2, 12)))] = True
        fitted, _ = fit_auto_mask_for_compute(raw, fit_mode="box", box_method="min_area_rect")
        assert np.all(fitted[raw])


def test_auto_mode_rejects_candidate_run(tmp_path) -> None:
    project = tmp_path / "p.ofcd"
    store = AutoMaskStore(project)
    store.create_run("r1", ["f.png"], (2, 2))
    store.write_frame(
        "r1",
        "f.png",
        np.ones((2, 2), dtype=bool),
        visibility="present",
        source="sam2",
        confidence=0.8,
    )
    store.finalize_run("r1", {}, status="candidate")
    with pytest.raises(RuntimeError, match="no accepted active run"):
        resolve_robot_mask_for_frame(project, AnnotationSchema(), "f.png", (2, 2), mask_mode="auto")


def test_build_frame_inputs_connects_active_raw_mask_to_fcd(tmp_path) -> None:
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.compute import GeomParams
    from openfcd.pipeline.frame import FrameInputsSnapshot, build_frame_inputs

    project_dir = tmp_path / "fcd-mask.ofcd"
    session = FileSessionStore.new(project_dir, "fcd-mask")
    frame_path = tmp_path / "f.png"
    frame_path.write_bytes(b"unused because def_img is supplied")
    session.project.mask.mode = "auto"
    session.project.data.frames_dir = str(tmp_path)
    session.project.data.pattern = "f.png"
    session.save()

    auto_store = AutoMaskStore(project_dir)
    auto_store.create_run("accepted-raw", ["f.png"], (6, 6))
    mask = np.zeros((6, 6), dtype=bool)
    mask[1:5, 2:4] = True
    auto_store.write_frame(
        "accepted-raw",
        "f.png",
        mask,
        visibility="partial",
        source="sam2",
        confidence=0.87,
    )
    auto_store.mark_ready_to_accept("accepted-raw", {"failure_count": 0})
    auto_store.activate_run("accepted-raw")

    ref = np.ones((6, 6), dtype=np.float64)
    snapshot = FrameInputsSnapshot.from_session(
        session.annotation,
        session.project,
        GeomParams(pattern_period_mm=1.2, alpha=1.0, h_p_eff_mm=1.0),
        ref,
        project_dir,
    )
    inputs = build_frame_inputs(
        snapshot,
        frame_path,
        fast_preview=False,
        def_img=ref.copy(),
    )
    session.close()

    assert inputs.robot_poly is None
    assert np.array_equal(inputs.robot_mask, mask)
    assert inputs.robot_mask_info == {
        "source": "sam2",
        "run_id": "accepted-raw",
        "visibility": "partial",
        "confidence": pytest.approx(0.87),
    }
