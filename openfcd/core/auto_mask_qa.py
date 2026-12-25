"""Per-frame quality assessment of automatically generated mask sequences.

Callers supply masks in display order and receive per-frame measurements and
the intervals that need human review. The module has no project, GUI or model
dependencies. Contact with an image edge is not an error by itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.ndimage import label

Visibility = Literal["present", "partial", "absent", "skipped"]
Severity = Literal["pass", "review", "failure"]
EdgeDirection = Literal["top", "bottom", "left", "right"]

_EDGE_ORDER: tuple[EdgeDirection, ...] = ("top", "bottom", "left", "right")


@dataclass(frozen=True)
class MaskFrame:
    """One mask and the declared visibility of the object.

    ``expected_edge_contacts`` lists the edges through which a partial object is
    declared to leave the image. An empty tuple accepts any edge.
    """

    name: str
    mask: np.ndarray | None
    visibility: Visibility = "present"
    confidence: float | None = None
    expected_edge_contacts: tuple[EdgeDirection, ...] = ()


@dataclass(frozen=True)
class MaskQAConfig:
    """Thresholds for generic temporal mask quality checks."""

    local_window: int = 7
    robust_z_threshold: float = 6.0
    zero_mad_relative_tolerance: float = 0.25
    min_largest_component_fraction: float = 0.80
    adjacent_iou_threshold: float = 0.10
    temporal_corroboration_iou_threshold: float = 0.85
    low_confidence_threshold: float = 0.50

    def __post_init__(self) -> None:
        if self.local_window < 3 or self.local_window % 2 == 0:
            raise ValueError("local_window must be an odd integer >= 3")
        if self.robust_z_threshold <= 0:
            raise ValueError("robust_z_threshold must be positive")
        for name in (
            "zero_mad_relative_tolerance",
            "min_largest_component_fraction",
            "adjacent_iou_threshold",
            "temporal_corroboration_iou_threshold",
            "low_confidence_threshold",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class FrameMaskMetrics:
    """Measurements and decisions for one sequence frame.

    Lengths are in pixels and ``centroid`` is (row, col). The ``*_robust_z``
    fields hold a relative deviation instead of a z-score when the local MAD is
    zero.
    """

    name: str
    index: int
    visibility: Visibility
    shape: tuple[int, int] | None
    shape_valid: bool
    empty: bool
    area: int
    component_count: int
    largest_component_fraction: float
    centroid: tuple[float, float] | None
    edge_contacts: tuple[EdgeDirection, ...]
    adjacent_iou: float | None
    confidence: float | None
    local_area_median: float | None
    local_area_mad: float | None
    area_robust_z: float | None
    centroid_step: float | None
    local_centroid_step_median: float | None
    local_centroid_step_mad: float | None
    centroid_step_robust_z: float | None
    severity: Severity
    flags: tuple[str, ...]
    anomaly_score: float


@dataclass(frozen=True)
class MaskQAInterval:
    """A consecutive sequence range requiring human attention."""

    start_index: int
    end_index: int
    frame_names: tuple[str, ...]
    severity: Severity
    representative_indices: tuple[int, ...]
    representative_frames: tuple[str, ...]


@dataclass(frozen=True)
class MaskQAResult:
    """Per-frame metrics, review intervals and the mask shape checked against."""

    frames: tuple[FrameMaskMetrics, ...]
    intervals: tuple[MaskQAInterval, ...]
    expected_shape: tuple[int, int] | None

    @property
    def failure_count(self) -> int:
        return sum(frame.severity == "failure" for frame in self.frames)

    @property
    def review_count(self) -> int:
        return sum(frame.severity == "review" for frame in self.frames)


@dataclass
class _MutableMetrics:
    frame: MaskFrame
    index: int
    array: np.ndarray | None
    shape: tuple[int, int] | None
    shape_valid: bool
    empty: bool
    area: int
    component_count: int
    largest_component_fraction: float
    centroid: tuple[float, float] | None
    edge_contacts: tuple[EdgeDirection, ...]
    adjacent_iou: float | None = None
    local_area_median: float | None = None
    local_area_mad: float | None = None
    area_robust_z: float | None = None
    centroid_step: float | None = None
    local_centroid_step_median: float | None = None
    local_centroid_step_mad: float | None = None
    centroid_step_robust_z: float | None = None
    flags: list[str] = field(default_factory=list)
    hard_failure: bool = False
    anomaly_score: float = 0.0


def _normalise_mask(mask: np.ndarray | None) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    if mask is None:
        return None, None
    array = np.asarray(mask)
    if array.ndim != 2:
        return None, None
    return array.astype(bool, copy=False), (int(array.shape[0]), int(array.shape[1]))


def _edge_contacts(mask: np.ndarray) -> tuple[EdgeDirection, ...]:
    if not mask.any():
        return ()
    contacts = {
        "top": bool(mask[0, :].any()),
        "bottom": bool(mask[-1, :].any()),
        "left": bool(mask[:, 0].any()),
        "right": bool(mask[:, -1].any()),
    }
    return tuple(edge for edge in _EDGE_ORDER if contacts[edge])


def _component_metrics(mask: np.ndarray) -> tuple[int, float]:
    if not mask.any():
        return 0, 0.0
    labelled, count = label(mask)
    areas = np.bincount(labelled.reshape(-1))[1:]
    largest_fraction = float(areas.max() / areas.sum()) if areas.size else 0.0
    return int(count), largest_fraction


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return None
    return float(rows.mean()), float(cols.mean())


def _iou(left: np.ndarray | None, right: np.ndarray | None) -> float | None:
    if left is None or right is None or left.shape != right.shape:
        return None
    union = np.logical_or(left, right).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(left, right).sum() / union)


def _median_mad(values: Sequence[float]) -> tuple[float | None, float | None]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    if finite.size == 0:
        return None, None
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    return median, mad


def _robust_anomaly(
    value: float | None,
    peers: Sequence[float],
    *,
    config: MaskQAConfig,
) -> tuple[float | None, float | None, float | None, bool]:
    if value is None or not np.isfinite(value):
        return None, None, None, False
    median, mad = _median_mad(peers)
    if median is None or mad is None or len(peers) < 3:
        return median, mad, None, False
    delta = abs(float(value) - median)
    if mad > 0:
        robust_z = float(0.6744897501960817 * delta / mad)
        return median, mad, robust_z, robust_z > config.robust_z_threshold
    scale = max(abs(median), 1.0)
    relative_delta = float(delta / scale)
    return median, mad, relative_delta, relative_delta > config.zero_mad_relative_tolerance


def _analysis_window(index: int, count: int, radius: int) -> range:
    return range(max(0, index - radius), min(count, index + radius + 1))


def _initial_metrics(
    frame: MaskFrame, index: int, expected_shape: tuple[int, int] | None
) -> _MutableMetrics:
    array, shape = _normalise_mask(frame.mask)
    shape_valid = array is not None and (expected_shape is None or shape == expected_shape)
    if array is None:
        empty = True
        area = 0
        components = 0
        largest_fraction = 0.0
        centroid = None
        contacts: tuple[EdgeDirection, ...] = ()
    else:
        empty = not bool(array.any())
        area = int(array.sum())
        components, largest_fraction = _component_metrics(array)
        centroid = _centroid(array)
        contacts = _edge_contacts(array)
    return _MutableMetrics(
        frame=frame,
        index=index,
        array=array,
        shape=shape,
        shape_valid=shape_valid,
        empty=empty,
        area=area,
        component_count=components,
        largest_component_fraction=largest_fraction,
        centroid=centroid,
        edge_contacts=contacts,
    )


def _add_flag(
    metrics: _MutableMetrics, flag: str, *, failure: bool = False, score: float = 1.0
) -> None:
    if flag not in metrics.flags:
        metrics.flags.append(flag)
    metrics.hard_failure = metrics.hard_failure or failure
    metrics.anomaly_score = max(metrics.anomaly_score, float(score))


def _apply_semantic_checks(metrics: _MutableMetrics, config: MaskQAConfig) -> None:
    visibility = metrics.frame.visibility
    if visibility not in {"present", "partial", "absent", "skipped"}:
        raise ValueError(f"unsupported visibility: {visibility!r}")
    if visibility == "skipped":
        return
    if not metrics.shape_valid:
        _add_flag(metrics, "invalid_shape", failure=True, score=10.0)
        return
    if visibility == "present" and metrics.empty:
        _add_flag(metrics, "present_empty", failure=True, score=10.0)
    elif visibility == "absent" and not metrics.empty:
        _add_flag(metrics, "absent_nonempty", score=6.0)
    elif visibility == "partial":
        if metrics.empty:
            _add_flag(metrics, "partial_empty", failure=True, score=10.0)
        elif not metrics.edge_contacts:
            _add_flag(metrics, "partial_without_edge_contact", score=5.0)
        elif metrics.frame.expected_edge_contacts:
            declared = set(metrics.frame.expected_edge_contacts)
            if not declared.intersection(metrics.edge_contacts):
                _add_flag(metrics, "partial_edge_direction_mismatch", score=5.0)

    if (
        visibility in {"present", "partial"}
        and not metrics.empty
        and metrics.largest_component_fraction < config.min_largest_component_fraction
    ):
        _add_flag(metrics, "fragmented", score=3.0)
    confidence = metrics.frame.confidence
    if confidence is not None:
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            _add_flag(metrics, "invalid_confidence", score=4.0)
        elif confidence < config.low_confidence_threshold and visibility in {"present", "partial"}:
            _add_flag(
                metrics,
                "low_confidence",
                score=1.0 + (config.low_confidence_threshold - confidence),
            )


def _apply_temporal_checks(metrics: list[_MutableMetrics], config: MaskQAConfig) -> None:
    valid_visibilities = {"present", "partial"}
    radius = config.local_window // 2
    for index, current in enumerate(metrics):
        if index > 0:
            previous = metrics[index - 1]
            if (
                current.frame.visibility in valid_visibilities
                and previous.frame.visibility in valid_visibilities
                and current.shape_valid
                and previous.shape_valid
            ):
                current.adjacent_iou = _iou(previous.array, current.array)
                if previous.centroid is not None and current.centroid is not None:
                    current.centroid_step = float(
                        np.hypot(
                            current.centroid[0] - previous.centroid[0],
                            current.centroid[1] - previous.centroid[1],
                        )
                    )
                if (
                    current.adjacent_iou is not None
                    and current.adjacent_iou < config.adjacent_iou_threshold
                ):
                    _add_flag(
                        current,
                        "low_adjacent_iou",
                        score=1.0 + config.adjacent_iou_threshold - current.adjacent_iou,
                    )

        if (
            current.frame.visibility not in valid_visibilities
            or current.empty
            or not current.shape_valid
        ):
            continue
        neighbours = [
            metrics[position]
            for position in _analysis_window(index, len(metrics), radius)
            if position != index
            and metrics[position].frame.visibility in valid_visibilities
            and metrics[position].shape_valid
            and not metrics[position].empty
        ]
        area_peers = [float(item.area) for item in neighbours]
        (
            current.local_area_median,
            current.local_area_mad,
            current.area_robust_z,
            area_anomaly,
        ) = _robust_anomaly(float(current.area), area_peers, config=config)
        if area_anomaly:
            _add_flag(
                current,
                "local_area_anomaly",
                score=2.0 + float(current.area_robust_z or 0.0),
            )

    step_values = [item.centroid_step for item in metrics]
    for index, current in enumerate(metrics):
        if current.centroid_step is None:
            continue
        step_peers = [
            float(step_values[position])
            for position in _analysis_window(index, len(metrics), radius)
            if position != index and step_values[position] is not None
        ]
        (
            current.local_centroid_step_median,
            current.local_centroid_step_mad,
            current.centroid_step_robust_z,
            step_anomaly,
        ) = _robust_anomaly(current.centroid_step, step_peers, config=config)
        if step_anomaly:
            _add_flag(
                current,
                "local_centroid_step_anomaly",
                score=2.0 + float(current.centroid_step_robust_z or 0.0),
            )


def _freeze(metrics: _MutableMetrics, config: MaskQAConfig) -> FrameMaskMetrics:
    temporal_only = {"local_area_anomaly", "local_centroid_step_anomaly"}
    direct_flags = set(metrics.flags) - temporal_only
    temporal_corroborated = bool(set(metrics.flags) & temporal_only) and (
        metrics.adjacent_iou is not None
        and metrics.adjacent_iou < config.temporal_corroboration_iou_threshold
    )
    if metrics.frame.visibility == "skipped":
        severity: Severity = "pass"
    elif metrics.hard_failure:
        severity = "failure"
    elif direct_flags or temporal_corroborated:
        severity = "review"
    else:
        severity = "pass"
    return FrameMaskMetrics(
        name=metrics.frame.name,
        index=metrics.index,
        visibility=metrics.frame.visibility,
        shape=metrics.shape,
        shape_valid=metrics.shape_valid,
        empty=metrics.empty,
        area=metrics.area,
        component_count=metrics.component_count,
        largest_component_fraction=metrics.largest_component_fraction,
        centroid=metrics.centroid,
        edge_contacts=metrics.edge_contacts,
        adjacent_iou=metrics.adjacent_iou,
        confidence=metrics.frame.confidence,
        local_area_median=metrics.local_area_median,
        local_area_mad=metrics.local_area_mad,
        area_robust_z=metrics.area_robust_z,
        centroid_step=metrics.centroid_step,
        local_centroid_step_median=metrics.local_centroid_step_median,
        local_centroid_step_mad=metrics.local_centroid_step_mad,
        centroid_step_robust_z=metrics.centroid_step_robust_z,
        severity=severity,
        flags=tuple(metrics.flags),
        anomaly_score=metrics.anomaly_score,
    )


def group_review_intervals(frames: Sequence[FrameMaskMetrics]) -> tuple[MaskQAInterval, ...]:
    """Group consecutive non-passing frames and pick the first, worst and last for review."""

    intervals: list[MaskQAInterval] = []
    start = 0
    while start < len(frames):
        if frames[start].severity == "pass":
            start += 1
            continue
        end = start
        while end + 1 < len(frames) and frames[end + 1].severity != "pass":
            end += 1
        members = frames[start : end + 1]
        peak = max(
            range(start, end + 1),
            key=lambda index: (
                frames[index].severity == "failure",
                frames[index].anomaly_score,
                -index,
            ),
        )
        representatives = tuple(dict.fromkeys((start, peak, end)))
        severity: Severity = (
            "failure" if any(frame.severity == "failure" for frame in members) else "review"
        )
        intervals.append(
            MaskQAInterval(
                start_index=start,
                end_index=end,
                frame_names=tuple(frame.name for frame in members),
                severity=severity,
                representative_indices=representatives,
                representative_frames=tuple(frames[index].name for index in representatives),
            )
        )
        start = end + 1
    return tuple(intervals)


def assess_mask_sequence(
    frames: Sequence[MaskFrame],
    *,
    expected_shape: tuple[int, int] | None = None,
    config: MaskQAConfig | None = None,
) -> MaskQAResult:
    """Measure a mask sequence and identify compact human-review intervals."""

    resolved_config = config or MaskQAConfig()
    if expected_shape is None:
        for frame in frames:
            _, shape = _normalise_mask(frame.mask)
            if shape is not None:
                expected_shape = shape
                break
    if expected_shape is not None:
        expected_shape = (int(expected_shape[0]), int(expected_shape[1]))
        if expected_shape[0] <= 0 or expected_shape[1] <= 0:
            raise ValueError("expected_shape dimensions must be positive")

    mutable = [_initial_metrics(frame, index, expected_shape) for index, frame in enumerate(frames)]
    for metrics in mutable:
        _apply_semantic_checks(metrics, resolved_config)
    _apply_temporal_checks(mutable, resolved_config)
    frozen = tuple(_freeze(metrics, resolved_config) for metrics in mutable)
    return MaskQAResult(
        frames=frozen,
        intervals=group_review_intervals(frozen),
        expected_shape=expected_shape,
    )
