from __future__ import annotations

import numpy as np
import pytest

from openfcd.core.auto_mask_qa import (
    MaskFrame,
    MaskQAConfig,
    assess_mask_sequence,
)


def _box(
    row: slice = slice(3, 7),
    col: slice = slice(4, 8),
    *,
    shape: tuple[int, int] = (12, 14),
) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[row, col] = True
    return mask


def test_pixel_metrics_cover_components_edges_and_adjacent_iou() -> None:
    first = _box()
    second = first.copy()
    second[9, 11] = True

    result = assess_mask_sequence(
        [
            MaskFrame("first", first),
            MaskFrame("second", second),
        ]
    )

    metrics = result.frames[1]
    assert metrics.area == 17
    assert metrics.component_count == 2
    assert metrics.largest_component_fraction == pytest.approx(16 / 17)
    assert metrics.centroid is not None
    assert metrics.edge_contacts == ()
    assert metrics.adjacent_iou == pytest.approx(16 / 17)


def test_touching_edge_alone_is_not_a_failure_or_review() -> None:
    touching = _box(slice(0, 4), slice(4, 8))

    result = assess_mask_sequence([MaskFrame("edge", touching, visibility="present")])

    metrics = result.frames[0]
    assert metrics.edge_contacts == ("top",)
    assert metrics.severity == "pass"
    assert metrics.flags == ()


def test_visibility_semantics_distinguish_failure_review_and_skip() -> None:
    empty = np.zeros((12, 14), dtype=bool)
    nonempty = _box()

    result = assess_mask_sequence(
        [
            MaskFrame("present-empty", empty, visibility="present"),
            MaskFrame("absent-nonempty", nonempty, visibility="absent"),
            MaskFrame("skipped", None, visibility="skipped"),
        ]
    )

    assert result.frames[0].severity == "failure"
    assert "present_empty" in result.frames[0].flags
    assert result.frames[1].severity == "review"
    assert "absent_nonempty" in result.frames[1].flags
    assert result.frames[2].severity == "pass"
    assert result.frames[2].flags == ()
    assert result.failure_count == 1
    assert result.review_count == 1


def test_partial_mask_requires_edge_and_honours_declared_direction() -> None:
    interior = _box()
    top = _box(slice(0, 4), slice(4, 8))

    result = assess_mask_sequence(
        [
            MaskFrame("interior", interior, visibility="partial"),
            MaskFrame(
                "wrong-side",
                top,
                visibility="partial",
                expected_edge_contacts=("bottom",),
            ),
            MaskFrame(
                "right-side",
                top,
                visibility="partial",
                expected_edge_contacts=("top",),
            ),
        ]
    )

    assert "partial_without_edge_contact" in result.frames[0].flags
    assert "partial_edge_direction_mismatch" in result.frames[1].flags
    assert "partial_edge_direction_mismatch" not in result.frames[2].flags


def test_shape_and_confidence_checks_are_explicit() -> None:
    result = assess_mask_sequence(
        [
            MaskFrame("good", _box(), confidence=0.9),
            MaskFrame("wrong-shape", _box(shape=(8, 8)), confidence=0.9),
            MaskFrame("low-confidence", _box(), confidence=0.1),
        ],
        expected_shape=(12, 14),
    )

    assert result.frames[1].severity == "failure"
    assert result.frames[1].flags == ("invalid_shape",)
    assert result.frames[2].severity == "review"
    assert "low_confidence" in result.frames[2].flags


def test_local_area_outlier_forms_interval_with_first_peak_last_representatives() -> None:
    stable = _box()
    large = _box(slice(1, 11), slice(1, 13))
    frames = [MaskFrame(f"frame-{index}", large if index == 4 else stable) for index in range(9)]

    result = assess_mask_sequence(
        frames,
        config=MaskQAConfig(adjacent_iou_threshold=0.10),
    )

    assert "local_area_anomaly" in result.frames[4].flags
    assert result.frames[4].area_robust_z is not None
    assert len(result.intervals) == 1
    interval = result.intervals[0]
    assert interval.start_index == 4
    assert interval.end_index == 5
    assert interval.representative_indices == (4, 5)
    assert interval.representative_frames == ("frame-4", "frame-5")


def test_small_smooth_motion_deviation_is_diagnostic_not_review_work() -> None:
    frames = []
    for index, col0 in enumerate((20, 21, 22, 24, 25, 26, 27)):
        mask = np.zeros((40, 100), dtype=bool)
        mask[10:30, col0 : col0 + 30] = True
        frames.append(MaskFrame(f"frame-{index}", mask))

    result = assess_mask_sequence(frames)

    assert any("local_centroid_step_anomaly" in frame.flags for frame in result.frames)
    assert result.review_count == 0


def test_consecutive_failures_choose_first_peak_and_last_only() -> None:
    stable = _box()
    empty = np.zeros_like(stable)
    frames = [
        MaskFrame("before", stable),
        MaskFrame("review-1", stable, confidence=0.1),
        MaskFrame("failure-peak", empty),
        MaskFrame("review-3", stable, confidence=0.1),
        MaskFrame("after", stable),
    ]

    result = assess_mask_sequence(
        frames,
        config=MaskQAConfig(adjacent_iou_threshold=0.0),
    )

    interval = result.intervals[0]
    assert interval.severity == "failure"
    assert interval.representative_indices == (1, 2, 3)
    assert interval.representative_frames == ("review-1", "failure-peak", "review-3")


def test_config_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="odd integer"):
        MaskQAConfig(local_window=4)
    with pytest.raises(ValueError, match="between 0 and 1"):
        MaskQAConfig(low_confidence_threshold=1.1)
