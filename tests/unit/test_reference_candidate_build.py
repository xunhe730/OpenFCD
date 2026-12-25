"""Building, activating and assessing reference image candidates."""

from types import SimpleNamespace

import numpy as np
import pytest
from skimage.io import imsave

from openfcd.core.reference_candidates import (
    activate_candidate,
    assess_candidate,
    build_masked_mean,
    write_candidate,
)
from openfcd.io.annotation import AnnotationSchema, PolygonData

SIZE = 128


def _checkerboard() -> np.ndarray:
    rows, cols = np.indices((SIZE, SIZE))
    return 128.0 + 60.0 * np.sin(np.pi * rows / 8) * np.sin(np.pi * cols / 8)


def _save_color_frames(directory, images):
    paths = []
    for index, image in enumerate(images):
        path = directory / f"frame_{index:06d}.png"
        imsave(path, np.repeat(image.astype(np.uint8)[..., None], 3, axis=2), check_contrast=False)
        paths.append(path)
    return paths


def _square(row: float, col: float, side: float) -> PolygonData:
    vertices = [[row, col], [row, col + side], [row + side, col + side], [row + side, col]]
    return PolygonData(vertices=vertices, label="body", visible=True)


def _moving_body(paths) -> AnnotationSchema:
    return AnnotationSchema(
        frame_polygons={path.name: [_square(56, 30 + 6 * i, 16)] for i, path in enumerate(paths)}
    )


def test_few_source_frames_are_enough(tmp_path):
    clean = _checkerboard()
    paths = _save_color_frames(tmp_path, [clean] * 4)

    reference, coverage, build = build_masked_mean(paths, _moving_body(paths), pad_px=0)

    assert build["minimum_valid_count"] == 4
    assert 0.0 < coverage.mean() < 0.1
    assert np.isfinite(reference).all()
    assert np.abs(255.0 * reference - np.floor(clean))[~coverage].max() < 0.01


def test_pixels_hidden_in_every_frame_give_a_clear_error(tmp_path):
    paths = _save_color_frames(tmp_path, [_checkerboard()] * 3)
    annotation = AnnotationSchema(polygons=[_square(0, 0, SIZE)])

    with pytest.raises(ValueError, match="No pixel is visible"):
        build_masked_mean(paths, annotation, pad_px=2)


def test_edge_occluder_is_removed_from_color_frames(tmp_path):
    clean = _checkerboard()
    occluded = clean.copy()
    occluded[30:96, :22] = 255.0
    paths = _save_color_frames(tmp_path, [clean] * 9 + [occluded])

    reference, _, build = build_masked_mean(paths, _moving_body(paths), pad_px=0)

    assert build["edge_occluder_frames"] == 1
    assert np.abs(255.0 * reference - np.floor(clean))[36:90, :20].max() < 1.0


def test_activation_leaves_one_active_candidate():
    artifacts = {"array": "references/a/reference.npy"}
    approved = {"status": "approved"}
    candidates = [
        {"id": "legacy", "kind": "legacy", "status": "legacy", "artifacts": artifacts},
        {"id": "a", "status": "reviewed", "review": approved, "artifacts": artifacts},
        {"id": "b", "status": "reviewed", "review": approved, "artifacts": artifacts},
    ]
    project = SimpleNamespace(reference=SimpleNamespace(candidates=candidates))

    for candidate_id in ("legacy", "a", "b"):
        activate_candidate(project, candidate_id)

    assert [item["status"] for item in candidates] == ["legacy", "reviewed", "active"]


def test_frame_of_another_size_fails_the_assessment(tmp_path):
    candidate = write_candidate(
        tmp_path,
        candidate_id="a",
        label="a",
        kind="masked_mean_reconstructed",
        array=_checkerboard(),
        mask=None,
        graph={},
    )
    same, cropped = _save_color_frames(tmp_path, [_checkerboard(), _checkerboard()[:96]])

    assert assess_candidate(tmp_path, candidate, [same])["status"] == "pass"
    assert assess_candidate(tmp_path, candidate, [same, cropped])["status"] == "fail"
    assert candidate["compatibility"]["status"] == "fail"
