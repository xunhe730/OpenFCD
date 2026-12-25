"""Body polygons, ROI, profile line and wave segments.

Annotations are stored as JSON. Polygon vertices are (row, col) image pixels.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PolygonData(BaseModel):
    """A closed polygon with (row, col) vertices in px."""

    vertices: list[list[float]]
    label: str = "body"
    visible: bool = True

    @field_validator("vertices")
    @classmethod
    def _require_min_vertices(cls, v: list) -> list:
        if len(v) < 3:
            raise ValueError(f"A polygon needs at least 3 vertices, got {len(v)}")
        return v

    @property
    def vertex_count(self) -> int:
        return len(self.vertices)

    def as_rc_array(self) -> np.ndarray:
        """Return the vertices as an (N, 2) array of (row, col)."""
        return np.array(self.vertices, dtype=np.float64)


class ROIData(BaseModel):
    """Region of interest in px; ``x`` runs along columns and ``y`` along rows."""

    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0


class WaveSegment(BaseModel):
    """A wave analysis segment spanning ``[s_lo_mm, s_hi_mm]`` of profile arc length."""

    model_config = ConfigDict(frozen=True)

    s_lo_mm: float
    s_hi_mm: float
    label: str = ""  # the UI shows "Segment N" when empty
    color: str = "#1f77b4"  # hex colour
    visible: bool = True

    @field_validator("s_hi_mm")
    @classmethod
    def _check(cls, v: float, info) -> float:
        lo = info.data.get("s_lo_mm")
        if lo is not None and v <= lo:
            raise ValueError(f"s_hi_mm ({v}) must be > s_lo_mm ({lo})")
        return v


class WaveStatsConfig(BaseModel):
    """Wave segments per frame, keyed by ``str(frame_idx)``.

    A missing key means the frame has no segments. ``peak_prominence_k`` applies
    to all frames. Unknown keys are ignored so that older files still load.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    segments_by_frame: dict[str, list[WaveSegment]] = Field(default_factory=dict)
    peak_prominence_k: float = Field(default=0.3, ge=0.05, le=2.0)

    def segments_for_frame(self, frame_idx: int | str) -> list[WaveSegment]:
        """Return the segment list for ``frame_idx`` (empty list if none)."""
        return list(self.segments_by_frame.get(str(frame_idx), []))


class ProfileLineData(BaseModel):
    """A profile line between two (row, col) pixel endpoints."""

    model_config = ConfigDict(frozen=True)

    start: tuple[float, float]
    end: tuple[float, float]
    label: str = "profile"


class AnnotationSchema(BaseModel):
    """Annotation of one batch.

    ``frame_polygons`` maps a frame name to polygons that replace ``polygons``
    for that frame. ``dilate_cells * cell_mm`` is the mask dilation in mm.
    """

    model_config = ConfigDict(extra="ignore")

    condition: str = "default"
    frame_range: str = ""
    anchor_frame: str = ""
    polygons: list[PolygonData] = Field(default_factory=list)
    frame_polygons: dict[str, list[PolygonData]] = Field(default_factory=dict)
    roi: ROIData = Field(default_factory=ROIData)
    dilate_cells: float = 3.0
    cell_mm: float = 1.2
    created: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    note: str = ""
    wave_stats: WaveStatsConfig | None = None
    profile_line: ProfileLineData | None = None

    @field_validator("polygons", mode="before")
    @classmethod
    def _coerce_legacy(cls, v):
        """Accept a bare list of (row, col) pairs as a single polygon."""
        if isinstance(v, list) and v and isinstance(v[0], (list, tuple)):
            return [{"vertices": v, "label": "body"}]
        return v

    def primary_polygon(self) -> PolygonData | None:
        """Return the first visible polygon, or None."""
        for p in self.polygons:
            if p.visible:
                return p
        return None


def load(path: str | Path) -> AnnotationSchema:
    """Load an annotation JSON file, converting older layouts."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Older files store a single polygon under "manual_polygon".
    if "manual_polygon" in data and "polygons" not in data:
        data["polygons"] = [{"vertices": data.pop("manual_polygon"), "label": "body"}]
    if isinstance(data.get("roi"), dict) and "x" not in data["roi"]:
        # Older files may name the ROI origin x_mm / y_mm. The values are read
        # without unit conversion.
        roi = data["roi"]
        data["roi"] = {
            "x": roi.get("x_mm", roi.get("x", 0)),
            "y": roi.get("y_mm", roi.get("y", 0)),
            "width": roi.get("width", 0),
            "height": roi.get("height", 0),
        }
    return AnnotationSchema.model_validate(data)


def save(path: str | Path, ann: AnnotationSchema) -> None:
    """Atomically write an annotation to a JSON file, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(ann.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def validate(path: str | Path) -> list[str]:
    """Return the errors found in an annotation file; empty if it loads.

    Malformed JSON, unreadable files and schema violations are reported in the
    list. Other exceptions indicate a bug and propagate.
    """
    from pydantic import ValidationError

    try:
        load(path)
        return []
    except (json.JSONDecodeError, OSError, ValidationError, ValueError) as e:
        return [str(e)]
