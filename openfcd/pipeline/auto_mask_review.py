"""Review-sheet rendering for auto-mask annotation results."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skimage.io import imread

from openfcd.io.image import scan_frames
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.scale import body_padding_px, project_scale


@dataclass(frozen=True)
class AutoMaskReviewSummary:
    output: str
    frames_rendered: int
    needs_review_count: int
    anchors_count: int


def _load_report(project_dir: Path) -> dict[str, Any]:
    report_path = project_dir / "annotations" / "auto_mask_report.json"
    if not report_path.exists():
        return {"frames": [], "anchors": [], "needs_review_count": 0}
    return json.loads(report_path.read_text(encoding="utf-8"))


def confirm_auto_mask_frame(project_path: str | Path, frame_name: str) -> dict[str, Any]:
    """Mark one frame of the auto-mask report as confirmed and return its record.

    Only the report changes; the annotation geometry is not modified.
    """
    project_dir = Path(project_path)
    report_path = project_dir / "annotations" / "auto_mask_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"auto-mask report not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    found: dict[str, Any] | None = None
    for rec in report.get("frames", []):
        if rec.get("frame") == frame_name:
            rec["confirmed"] = True
            rec["needs_review"] = False
            rec["review_status"] = "confirmed"
            found = rec
            break
    if found is None:
        raise ValueError(f"frame not found in auto-mask report: {frame_name}")
    report["needs_review_count"] = sum(
        1 for rec in report.get("frames", []) if rec.get("needs_review")
    )
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return found


def _frame_report_map(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(rec.get("frame")): dict(rec) for rec in report.get("frames", [])}


def _select_review_frames(
    frame_names: list[str],
    report: dict[str, Any],
    *,
    max_frames: int,
    mode: str,
) -> list[str]:
    if max_frames <= 0:
        raise ValueError("max_frames must be positive")
    records = _frame_report_map(report)
    anchors = [name for name in report.get("anchors", []) if name in frame_names]
    needs_review = [
        name
        for name in frame_names
        if records.get(name, {}).get("needs_review") and name not in anchors
    ]
    if mode == "needs-review":
        selected = anchors + needs_review
    elif mode == "all":
        selected = list(frame_names)
    elif mode == "sample":
        selected = anchors + needs_review
        remaining = [name for name in frame_names if name not in selected]
        if remaining:
            slots = max_frames - len(selected)
            if slots > 0:
                if slots >= len(remaining):
                    selected.extend(remaining)
                else:
                    idxs = np.linspace(0, len(remaining) - 1, slots).round().astype(int)
                    selected.extend(remaining[int(i)] for i in idxs)
    else:
        raise ValueError("mode must be one of: sample, needs-review, all")
    deduped = list(dict.fromkeys(selected))
    return deduped[:max_frames]


def _as_display_image(path: Path) -> np.ndarray:
    image = imread(str(path))
    arr = np.asarray(image)
    if arr.ndim == 2:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
        if hi > lo:
            arr = (arr - lo) / (hi - lo)
        else:
            arr = np.zeros_like(arr, dtype=float)
        return np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[..., :3].astype(float)
        if arr.max() > 1.0:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)
    raise ValueError(f"Unsupported image shape for review: {arr.shape}")


def render_auto_mask_review(
    project_path: str | Path,
    output: str | Path | None = None,
    *,
    max_frames: int = 24,
    mode: str = "sample",
) -> AutoMaskReviewSummary:
    """Render a PNG contact sheet for auto-mask review."""
    project_dir = Path(project_path)
    output_path = Path(output) if output else project_dir / "annotations" / "auto_mask_review.png"
    store = FileSessionStore.open(project_dir)
    try:
        frames = scan_frames(Path(store.project.data.frames_dir), store.project.data.pattern)
        if not frames:
            raise ValueError("project contains no frames to review")
        frame_by_name = {frame.name: frame for frame in frames}
        frame_names = [frame.name for frame in frames]
        report = _load_report(project_dir)
        records = _frame_report_map(report)
        selected = _select_review_frames(frame_names, report, max_frames=max_frames, mode=mode)
        if not selected:
            raise ValueError("no frames selected for review")

        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.patches import Polygon as MplPolygon
        from skimage.draw import polygon as draw_polygon
        from skimage.morphology import dilation, disk

        cols = min(4, len(selected))
        rows = int(np.ceil(len(selected) / cols))
        fig = Figure(figsize=(cols * 4.0, rows * 3.2))
        axes = fig.subplots(rows, cols, squeeze=False)
        pad_px = body_padding_px(store.annotation, project_scale(store.project, project_dir))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, name in zip(axes.ravel(), selected, strict=False):
            display_image = _as_display_image(frame_by_name[name])
            ax.imshow(display_image)
            rec = records.get(name, {})
            polys = store.annotation.frame_polygons.get(name, [])
            poly = next((p for p in polys if p.visible and p.vertex_count >= 3), None)
            source = str(
                rec.get("source") or ("anchor" if name in report.get("anchors", []) else "unknown")
            )
            needs_review = bool(rec.get("needs_review"))
            confirmed = bool(rec.get("confirmed"))
            if confirmed:
                color = "#3b82f6"
            elif source == "anchor":
                color = "#22c55e"
            elif needs_review:
                color = "#ef4444"
            else:
                color = "#f97316"
            if poly is not None:
                xy = [(float(c), float(r)) for r, c in poly.vertices]
                # Reconstruction widens the outline by the body margin; shade the
                # widened area so that anything left uncovered shows.
                effective = np.zeros(display_image.shape[:2], dtype=bool)
                rr, cc = draw_polygon(
                    [point[0] for point in poly.vertices],
                    [point[1] for point in poly.vertices],
                    shape=effective.shape,
                )
                effective[rr, cc] = True
                if pad_px:
                    effective = dilation(effective, disk(pad_px))
                overlay = np.ma.masked_where(~effective, effective)
                ax.imshow(
                    overlay,
                    cmap=ListedColormap([color]),
                    interpolation="nearest",
                    alpha=0.22,
                )
                ax.add_patch(
                    MplPolygon(
                        xy,
                        closed=True,
                        facecolor="none",
                        edgecolor=color,
                        linewidth=1.5,
                        alpha=0.95,
                    )
                )
            flags = ",".join(rec.get("flags", []) or [])
            confidence = rec.get("confidence")
            conf_text = "" if confidence is None else f" conf={float(confidence):.2f}"
            fit_mode = rec.get("fit_mode_applied") or rec.get("fit_mode_requested")
            fit_text = "" if not fit_mode else f" fit={fit_mode}"
            pad_text = f" pad={pad_px}px" if poly is not None else ""
            vertex_count = rec.get("canonical_vertex_count")
            vertex_text = "" if vertex_count is None else f" vertices={int(vertex_count)}"
            review_text = " REVIEW" if needs_review else ""
            confirmed_text = " CONFIRMED" if confirmed else ""
            title = (
                f"{name}\n"
                f"{source}{fit_text}{vertex_text}{pad_text}{conf_text}{review_text}{confirmed_text} {flags}"
            )
            ax.set_title(title, fontsize=8)
        fig.tight_layout(pad=0.8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        return AutoMaskReviewSummary(
            output=str(output_path),
            frames_rendered=len(selected),
            needs_review_count=int(report.get("needs_review_count", 0) or 0),
            anchors_count=len(report.get("anchors", []) or []),
        )
    finally:
        store.close()
