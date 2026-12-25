"""Regression coverage for exact-result CPU worker profiles."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from openfcd.io.annotation import AnnotationSchema
from openfcd.io.project import ProjectModel
from openfcd.performance import (
    PROFILE_SCHEMA_VERSION,
    _result_equal,
    _write_benchmark_progress,
    benchmark_progress_path,
    benchmark_worker_candidates,
    current_machine_descriptor,
    current_machine_id,
    load_verified_worker_profile,
    source_signature,
    write_worker_profile,
)
from openfcd.pipeline.frame import FrameResult
from openfcd.runtime import resolve_worker_selection


def _project() -> ProjectModel:
    return ProjectModel(
        format_version=0,
        name="profile-test",
        created=datetime.now(UTC).isoformat(),
        geometry={
            "pattern_period_mm": 1.2,
            "optical_stack": {
                "preset": "custom",
                "layers": [
                    {"thickness_mm": 4.0, "medium": "glass", "n": 1.5},
                    {"thickness_mm": 10.0, "medium": "water", "n": 1.333},
                ],
            },
        },
        data={"frames_dir": "/tmp/frames"},
    )


def _profile(signature: dict, workers: int = 3) -> dict:
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "machine_id": current_machine_id(),
        "machine": current_machine_descriptor(),
        "source_signature": signature,
        "selected_workers": workers,
        "candidates": [
            {"workers": 1, "exact_to_serial": True},
            {"workers": workers, "exact_to_serial": True},
        ],
    }


def test_matching_profile_selects_calibrated_workers(tmp_path) -> None:
    project = _project()
    annotation = AnnotationSchema()
    reference = np.arange(30, dtype=np.float64).reshape(5, 6)
    signature = source_signature(project, annotation, reference)
    write_worker_profile(tmp_path, _profile(signature))

    loaded = load_verified_worker_profile(tmp_path, signature)
    assert loaded is not None
    selection = resolve_worker_selection(
        -1,
        10,
        project_dir=tmp_path,
        project=project,
        annotation=annotation,
        reference=reference,
    )
    assert selection.workers == 3
    assert selection.mode == "calibrated"
    assert selection.profile_path is not None


def test_stale_reference_profile_falls_back_to_heuristic(tmp_path) -> None:
    project = _project()
    annotation = AnnotationSchema()
    reference = np.arange(30, dtype=np.float64).reshape(5, 6)
    write_worker_profile(tmp_path, _profile(source_signature(project, annotation, reference)))

    changed = reference.copy()
    changed[0, 0] += 1
    selection = resolve_worker_selection(
        -1,
        10,
        project_dir=tmp_path,
        project=project,
        annotation=annotation,
        reference=changed,
    )
    assert selection.mode == "heuristic"
    assert selection.workers >= 1


def test_explicit_workers_ignore_profile(tmp_path) -> None:
    project = _project()
    annotation = AnnotationSchema()
    reference = np.zeros((5, 6), dtype=np.float64)
    write_worker_profile(tmp_path, _profile(source_signature(project, annotation, reference)))
    selection = resolve_worker_selection(
        2,
        10,
        project_dir=tmp_path,
        project=project,
        annotation=annotation,
        reference=reference,
    )
    assert selection.workers == 2
    assert selection.mode == "explicit"


def test_benchmark_candidates_include_non_power_of_two_six() -> None:
    assert benchmark_worker_candidates(6, 20) == [1, 2, 4, 6]
    assert benchmark_worker_candidates(10, 20) == [1, 2, 4, 6, 8, 10]
    assert benchmark_worker_candidates(20, 20) == [1, 2, 4, 6, 8, 10, 12, 16, 20]


def test_benchmark_progress_checkpoint_is_queryable(tmp_path) -> None:
    _write_benchmark_progress(
        tmp_path,
        {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "status": "running",
            "current_workers": 4,
        },
    )
    import json

    payload = json.loads(benchmark_progress_path(tmp_path).read_text())
    assert payload["status"] == "running"
    assert payload["current_workers"] == 4


def test_exact_comparison_includes_qc_maps_and_nan_positions() -> None:
    eta = np.array([[1.0, np.nan]], dtype=np.float64)
    qc = {"valid_mask": np.array([[True, False]])}
    baseline = FrameResult(eta_mm=eta, qc_datasets=qc, diagnostics={"x": 1.0})
    exact = FrameResult(
        eta_mm=eta.copy(),
        qc_datasets={"valid_mask": qc["valid_mask"].copy()},
        diagnostics={"x": 1.0},
    )
    changed = FrameResult(
        eta_mm=eta.copy(),
        qc_datasets={"valid_mask": np.array([[False, False]])},
        diagnostics={"x": 1.0},
    )
    assert _result_equal(baseline, exact) == (True, None)
    assert _result_equal(baseline, changed) == (False, "qc_valid_mask_values")
