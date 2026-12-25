"""Candidate review is an explicit gate, separate from compatibility QC."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.core.reference_candidates import (
    activate_candidate,
    approve_candidate,
    candidate_is_approved,
    candidate_review_status,
    frames_missing_body_masks,
)
from openfcd.io.project import ProjectModel
from openfcd.io.store import FileSessionStore


def _project_with_candidate() -> ProjectModel:
    return ProjectModel(
        format_version=0,
        name="review",
        created="2026-01-01T00:00:00+00:00",
        geometry={
            "pattern_period_mm": 1.2,
            "optical_stack": {"preset": "custom", "layers": []},
        },
        data={"frames_dir": "/tmp", "pattern": "*.png"},
        reference={
            "mode": "build",
            "source": "reference_built.jpg",
            "candidates": [
                {
                    "id": "rebuilt",
                    "kind": "masked_mean_reconstructed",
                    "artifacts": {"array": "references/rebuilt/reference.npy"},
                    "status": "pending_review",
                }
            ],
        },
    )


def test_candidate_requires_operator_approval_before_activation() -> None:
    project = _project_with_candidate()

    with pytest.raises(ValueError, match="has not been approved yet"):
        activate_candidate(project, "rebuilt")

    candidate = project.reference.candidates[0]
    approve_candidate(candidate, note="visual overlay reviewed")
    assert candidate_review_status(candidate) == "approved"
    assert candidate_is_approved(candidate)

    activate_candidate(project, "rebuilt")
    assert project.reference.active_id == "rebuilt"
    assert project.reference.source == "references/rebuilt/reference.npy"
    assert candidate["status"] == "active"


def test_cli_requires_review_before_activation(tmp_path) -> None:
    project_path = tmp_path / "candidate.ofcd"
    store = FileSessionStore.new(project_path, "candidate")
    store.project.reference.candidates = _project_with_candidate().reference.candidates
    store.save()
    store.close()
    runner = CliRunner()

    blocked = runner.invoke(app, ["reference-activate", str(project_path), "--id", "rebuilt"])
    assert blocked.exit_code != 0
    assert "has not been approved yet" in blocked.output

    reviewed = runner.invoke(app, ["reference-review", str(project_path), "--id", "rebuilt"])
    assert reviewed.exit_code == 0, reviewed.output

    activated = runner.invoke(app, ["reference-activate", str(project_path), "--id", "rebuilt"])
    assert activated.exit_code == 0, activated.output
    reopened = FileSessionStore.open(project_path)
    try:
        assert reopened.project.reference.active_id == "rebuilt"
    finally:
        reopened.close()


def test_full_sequence_build_preflight_reports_missing_per_frame_masks() -> None:
    frames = [Path("frame_000001.png"), Path("frame_000002.png")]
    annotation = SimpleNamespace(frame_polygons={}, polygons=[])

    assert frames_missing_body_masks(frames, annotation) == frames


def test_edge_residual_mask_excludes_large_moving_border_occluder() -> None:
    import numpy as np

    from openfcd.core.reference_candidates import (
        _edge_residual_mask,
        _edge_residual_threshold,
    )

    rows, cols = np.indices((128, 128))
    reference = (110 + 60 * ((rows // 8 + cols // 8) % 2)).astype(float)
    frame = reference.copy()
    frame[30:96, :22] = 255.0
    mask = _edge_residual_mask(
        frame,
        reference,
        np.zeros(reference.shape, dtype=bool),
        pad_px=12,
        threshold=_edge_residual_threshold(reference),
    )

    assert mask[36:90, :24].mean() > 0.9
    assert not mask[36:90, 48:].any()


def test_masked_mean_corrects_edge_occluder_after_body_mean(tmp_path, monkeypatch) -> None:
    import numpy as np
    from skimage.io import imsave

    from openfcd.core import reference_candidates

    rows, cols = np.indices((128, 128))
    clean = (110 + 60 * ((rows // 8 + cols // 8) % 2)).astype(np.uint8)
    paths = []
    for index in range(10):
        image = clean.copy()
        if index == 9:
            image[30:96, :22] = 255
        path = tmp_path / f"frame_{index:06d}.png"
        imsave(path, image)
        paths.append(path)

    monkeypatch.setattr(
        reference_candidates,
        "_mask_for_frame",
        lambda frame, frame_name, annotation, pad_px: np.zeros(frame.shape, dtype=bool),
    )
    array, coverage, build = reference_candidates.build_masked_mean(
        paths,
        object(),
        pad_px=12,
    )

    np.testing.assert_allclose(array, clean, atol=1e-10)
    assert not coverage.any()
    assert build["edge_occluder_frames"] == 1
    assert build["edge_occluder_fraction"] > 0.0


def test_reference_build_writes_queryable_progress_checkpoint(tmp_path, monkeypatch) -> None:
    import json

    import numpy as np
    from skimage.io import imsave

    from openfcd.core import reference_candidates
    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.io.annotation import save as save_annotation

    project_dir = tmp_path / "progress.ofcd"
    store = FileSessionStore.new(project_dir, "progress")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(2):
        path = frames_dir / f"frame_{idx:06d}.png"
        imsave(str(path), np.full((32, 32), 100 + idx, dtype=np.uint8))
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "*.png"
    store.save()
    store.close()
    save_annotation(
        project_dir / "annotations" / "default.json",
        AnnotationSchema(
            frame_polygons={
                f"frame_{idx:06d}.png": [
                    PolygonData(vertices=[[4.0, 4.0], [4.0, 12.0], [12.0, 12.0]], label="body")
                ]
                for idx in range(2)
            }
        ),
    )

    def fake_build(paths, annotation, *, pad_px, progress):
        paths = list(paths)
        for index in range(1, len(paths) + 1):
            progress(index, len(paths))
        return (
            np.full((32, 32), 101.0),
            np.zeros((32, 32), dtype=bool),
            {"coverage_fraction": 0.0, "sources": []},
        )

    monkeypatch.setattr(reference_candidates, "build_masked_mean", fake_build)
    monkeypatch.setattr(
        reference_candidates, "assess_candidate", lambda *args, **kwargs: {"status": "unverified"}
    )
    progress = tmp_path / "reference-progress.json"
    result = CliRunner().invoke(
        app,
        [
            "reference-build",
            str(project_dir),
            "--id",
            "checkpoint",
            "--progress-file",
            str(progress),
        ],
    )

    assert result.exit_code == 0, result.output
    assert '"sources"' not in result.output
    payload = json.loads(progress.read_text())
    assert payload["status"] == "complete"
    assert payload["candidate_id"] == "checkpoint"
    assert payload["frames_done"] == payload["frames_total"] == 2


def test_candidate_artifact_paths_are_portable_between_windows_and_macos(tmp_path) -> None:
    import json

    import numpy as np

    from openfcd.core.reference_candidates import load_active_candidate, write_candidate

    project_dir = tmp_path / "portable.ofcd"
    project_dir.mkdir()
    candidate = write_candidate(
        project_dir,
        candidate_id="portable",
        label="portable",
        kind="masked_mean_reconstructed",
        array=np.arange(64, dtype=float).reshape(8, 8),
        mask=np.zeros((8, 8), dtype=bool),
        graph={"nodes": []},
    )
    assert all("\\" not in value for value in candidate["artifacts"].values())

    windows_candidate = json.loads(json.dumps(candidate))
    windows_candidate["artifacts"] = {
        key: value.replace("/", "\\") for key, value in candidate["artifacts"].items()
    }
    project = _project_with_candidate()
    project.reference.candidates = [windows_candidate]
    project.reference.active_id = "portable"

    loaded, _ = load_active_candidate(project, project_dir)
    np.testing.assert_array_equal(loaded, np.arange(64, dtype=float).reshape(8, 8))


def test_empty_reference_assessment_does_not_assume_dynamic_frames_are_static(
    tmp_path, monkeypatch
) -> None:
    from openfcd.core import reference_candidates

    project_path = tmp_path / "assess.ofcd"
    store = FileSessionStore.new(project_path, "assess")
    store.project.reference.candidates = _project_with_candidate().reference.candidates
    store.save()
    store.close()
    captured = {}

    def fake_assess(project_dir, candidate, evaluation_paths):
        captured["paths"] = list(evaluation_paths)
        return {"status": "unverified"}

    monkeypatch.setattr(reference_candidates, "assess_candidate", fake_assess)
    result = CliRunner().invoke(app, ["reference-assess", str(project_path), "--id", "rebuilt"])

    assert result.exit_code == 0, result.output
    assert captured["paths"] == []
