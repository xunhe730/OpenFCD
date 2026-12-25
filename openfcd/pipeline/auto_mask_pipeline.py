"""Propagate body masks from manually annotated anchor frames to a sequence.

Segmentation models run in a subprocess, so this module imports none of their
dependencies.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from openfcd.core.auto_mask_qa import MaskFrame as QAMaskFrame
from openfcd.core.auto_mask_qa import assess_mask_sequence
from openfcd.core.auto_mask_tracking import (
    decode_mask_rle,
    mask_quality_flags,
    mask_to_body_polygon,
    mask_to_box_polygon,
    polygon_metrics,
)
from openfcd.io.annotation import PolygonData
from openfcd.io.annotation import load as load_annotation
from openfcd.io.annotation import save as save_annotation
from openfcd.io.auto_mask_store import AutoMaskStore
from openfcd.io.image import scan_frames
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.base import CancelledError, CancelToken


@dataclass(frozen=True)
class AutoMaskOptions:
    backend: str = "sam2"
    backend_command: str | None = None
    checkpoint: str = ""
    overwrite: bool = False
    backend_options: dict[str, Any] | None = None
    fit_mode: str = "edge"
    edge_simplify_tolerance: float = 2.0
    edge_max_vertices: int = 128
    box_method: str = "min_area_rect"


def project_auto_mask_policy(project_path: str | Path) -> tuple[str, str]:
    """Return the fit mode and box method configured in ``project.yaml``."""
    from openfcd.io.project import ProjectModel

    project = ProjectModel.from_yaml(Path(project_path) / "project.yaml")
    return project.mask.auto_fit_mode, project.mask.auto_box_method


def _canonical_body(poly: PolygonData) -> PolygonData:
    return PolygonData(
        vertices=[[float(r), float(c)] for r, c in poly.vertices], label="body", visible=True
    )


def _anchor_polygons(
    annotation,
    explicit_names: set[str] | None = None,
) -> dict[str, PolygonData]:
    anchors: dict[str, PolygonData] = {}
    for frame_name, polys in sorted((annotation.frame_polygons or {}).items()):
        if explicit_names is not None and frame_name not in explicit_names:
            continue
        for poly in polys:
            if poly.visible and poly.label == "body" and poly.vertex_count >= 3:
                anchors[frame_name] = _canonical_body(poly)
                break
    return anchors


def _workflow_anchor_specs(workflow: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Return the source and visibility of each manual anchor listed in a workflow."""
    normalized: dict[str, dict[str, str]] = {}
    raw = workflow.get("anchors", {})
    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = []
        for value in raw:
            if isinstance(value, str):
                items.append((value, {}))
            elif isinstance(value, dict):
                name = value.get("frame_name", value.get("frame"))
                if name:
                    items.append((str(name), value))
    else:
        items = []
    for name, value in items:
        spec = value if isinstance(value, dict) else {}
        source = str(spec.get("source", "manual_anchor"))
        if source == "manual":
            source = "manual_anchor"
        if source not in {"manual_anchor", "manual_override"}:
            continue
        visibility = str(spec.get("visibility", "present"))
        if visibility not in {"present", "partial"}:
            continue
        normalized[str(name)] = {"source": source, "visibility": visibility}
    return normalized


def _workflow_frame_visibility(workflow: dict[str, Any], frame_name: str) -> str:
    for field in ("frame_states", "frames"):
        states = workflow.get(field)
        if isinstance(states, dict):
            value = states.get(frame_name)
            if isinstance(value, dict):
                visibility = str(value.get("visibility", "present"))
                if visibility in {"present", "partial", "absent", "skipped"}:
                    return visibility
    spec = _workflow_anchor_specs(workflow).get(frame_name)
    return spec["visibility"] if spec is not None else "present"


def _workflow_frame_disabled(workflow: dict[str, Any], frame_name: str) -> bool:
    states = workflow.get("frames")
    if isinstance(states, dict):
        state = states.get(frame_name)
        if isinstance(state, dict):
            return bool(state.get("disabled"))
    return frame_name in set(workflow.get("disabled_frame_names", []))


def _visible_inference_segments(
    frames: list[Path],
    workflow: dict[str, Any],
) -> list[list[Path]]:
    """Split the sequence at frames marked absent or skipped.

    Those frames are never sent to the backend, which keeps it from
    hallucinating a target across a point where the body leaves the view.
    """
    segments: list[list[Path]] = []
    current: list[Path] = []
    for frame in frames:
        visibility = _workflow_frame_visibility(workflow, frame.name)
        if visibility in {"absent", "skipped"}:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(frame)
    if current:
        segments.append(current)
    return segments


def _propagate_visible_segments(
    project_dir: Path,
    frames: list[Path],
    anchors: dict[str, PolygonData],
    workflow: dict[str, Any],
    options: AutoMaskOptions,
    cancel: CancelToken | None,
    progress_cb: Callable[[int, str], None] | None,
) -> tuple[dict[str, PolygonData], dict[str, Any]]:
    segments = _visible_inference_segments(frames, workflow)
    propagated: dict[str, PolygonData] = {}
    raw_frames: dict[str, dict[str, Any]] = {}
    frame_meta: dict[str, dict[str, Any]] = {}
    segment_reports: list[dict[str, Any]] = []
    artifacts: dict[str, Path] = {}
    merged_meta: dict[str, Any] = {}

    for segment_index, segment in enumerate(segments):
        segment_names = {frame.name for frame in segment}
        segment_anchors = {
            name: polygon for name, polygon in anchors.items() if name in segment_names
        }
        if not segment_anchors:
            raise ValueError(
                "each visible interval separated by absent/skipped frames requires "
                f"a present/partial manual anchor; interval={segment[0].name}..{segment[-1].name}"
            )
        if cancel is not None:
            cancel.check()
        if progress_cb:
            progress_cb(
                15 + int(50 * segment_index / max(1, len(segments))),
                f"Propagating visible interval {segment_index + 1}/{len(segments)}",
            )
        segment_polygons, segment_meta = _propagate(
            project_dir,
            segment,
            segment_anchors,
            options,
            cancel,
            progress_cb,
            file_suffix=f"_{segment_index + 1}" if segment_index else "",
        )
        propagated.update(segment_polygons)
        raw_frames.update(segment_meta.pop("_raw_frames", {}))
        artifacts.update(segment_meta.pop("_artifacts", {}))
        frame_meta.update(segment_meta.get("frame_meta", {}))
        segment_reports.append(
            {
                "start_frame": segment[0].name,
                "end_frame": segment[-1].name,
                "anchor_frames": sorted(segment_anchors),
                "backend_report": segment_meta.get("backend_report", {}),
            }
        )
        merged_meta = merged_meta or segment_meta

    if len(segments) > 1 and "output.json" in artifacts:
        # The output of the first interval is extended to all of them, so that
        # one file holds every cached mask.
        output = artifacts["output.json"]
        payload = json.loads(output.read_text(encoding="utf-8"))
        payload["frames"] = list(raw_frames.values())
        payload["failure_frames"] = [name for name, rec in raw_frames.items() if "failure" in rec]
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    merged_meta["frame_meta"] = frame_meta
    merged_meta["segments"] = segment_reports
    merged_meta["_raw_frames"] = raw_frames
    merged_meta["_artifacts"] = artifacts
    return propagated, merged_meta


def _polygon_mask(poly: PolygonData, image_shape: tuple[int, int]) -> np.ndarray:
    from skimage.draw import polygon as draw_polygon

    mask = np.zeros(image_shape, dtype=bool)
    points = poly.as_rc_array()
    rr, cc = draw_polygon(points[:, 0], points[:, 1], shape=image_shape)
    mask[rr, cc] = True
    return mask


def _polygon_to_axis_box(poly: PolygonData) -> PolygonData:
    arr = poly.as_rc_array()
    r0, c0 = arr.min(axis=0)
    r1, c1 = arr.max(axis=0)
    return PolygonData(
        vertices=[
            [float(r0), float(c0)],
            [float(r0), float(c1)],
            [float(r1), float(c1)],
            [float(r1), float(c0)],
        ],
        label="body",
        visible=True,
    )


def _fake_propagate(
    frames: list[Path],
    anchors: dict[str, PolygonData],
    options: AutoMaskOptions,
) -> tuple[dict[str, PolygonData], dict[str, Any]]:
    if not anchors:
        raise ValueError("auto-mask requires at least one visible body polygon anchor")
    first_anchor = anchors[sorted(anchors)[0]]
    out: dict[str, PolygonData] = {}
    frame_meta: dict[str, dict[str, Any]] = {}
    for frame in frames:
        poly = anchors.get(frame.name, first_anchor)
        if options.fit_mode == "box":
            poly = _polygon_to_axis_box(poly)
        out[frame.name] = poly
        frame_meta[frame.name] = {
            "confidence": 1.0 if frame.name in anchors else 0.5,
            "source": "anchor" if frame.name in anchors else "propagated",
            "fit_mode_requested": options.fit_mode,
            "fit_mode_applied": options.fit_mode,
            "canonical_vertex_count": poly.vertex_count,
        }
    return out, {"mode": "fake", "frame_meta": frame_meta, "_raw_frames": {}}


def _split_command(command: str, *, windows: bool = sys.platform == "win32") -> list[str]:
    """Split a command line into arguments; on Windows a backslash separates folders."""
    lexer = shlex.shlex(command, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    if windows:
        lexer.escape = ""
    return list(lexer)


def _default_backend_command(options: AutoMaskOptions) -> list[str]:
    env_cmd = os.environ.get("OPENFCD_AUTO_MASK_BACKEND_COMMAND")
    if options.backend_command:
        return _split_command(options.backend_command)
    if env_cmd:
        return _split_command(env_cmd)
    if options.backend == "sam2":
        return [sys.executable, "-m", "openfcd.backends.sam2_mask_backend"]
    raise RuntimeError(
        f"backend '{options.backend}' requires --backend-command; "
        "OpenFCD core does not import model dependencies"
    )


def _validate_fit_options(options: AutoMaskOptions) -> None:
    if options.fit_mode not in {"edge", "box"}:
        raise ValueError("fit_mode must be one of: edge, box")
    if options.edge_simplify_tolerance < 0:
        raise ValueError("edge_simplify_tolerance must be non-negative")
    if options.edge_max_vertices < 3:
        raise ValueError("edge_max_vertices must be at least 3")
    if options.box_method not in {"min_area_rect", "axis_aligned"}:
        raise ValueError("box_method must be one of: min_area_rect, axis_aligned")


def _fit_payload(options: AutoMaskOptions) -> dict[str, Any]:
    return {
        "mode": options.fit_mode,
        "box_method": options.box_method,
        "edge_simplify_tolerance": float(options.edge_simplify_tolerance),
        "edge_max_vertices": int(options.edge_max_vertices),
    }


def _polygon_from_backend_record(
    rec: dict[str, Any],
    options: AutoMaskOptions | None = None,
) -> PolygonData | None:
    """Convert a backend record to a polygon, preferring vertices over an RLE mask."""
    verts = rec.get("vertices")
    if verts:
        return PolygonData(vertices=verts, label="body", visible=True)
    rle = rec.get("mask_rle")
    if rle:
        mask = decode_mask_rle(rle)
        if options is not None and options.fit_mode == "box":
            return mask_to_box_polygon(mask, method=options.box_method)
        return mask_to_body_polygon(
            mask,
            tolerance=options.edge_simplify_tolerance if options is not None else 2.0,
            max_vertices=options.edge_max_vertices if options is not None else 128,
        )
    return None


def _subprocess_propagate(
    project_dir: Path,
    frames: list[Path],
    anchors: dict[str, PolygonData],
    options: AutoMaskOptions,
    cancel: CancelToken | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    file_suffix: str = "",
) -> tuple[dict[str, PolygonData], dict[str, Any]]:
    work_dir = project_dir / "annotations" / "auto_mask_backend"
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest = work_dir / f"manifest{file_suffix}.json"
    output = work_dir / f"output{file_suffix}.json"
    payload = {
        "schema_version": 2,
        "task": "auto_mask",
        "backend": options.backend,
        "checkpoint": options.checkpoint,
        "work_dir": str(work_dir),
        "canonical_output": {
            "type": "PolygonData",
            "label": "body",
            "visible": True,
            "coordinate_order": "row_col",
            "single_polygon_per_frame": True,
            "repeat_last_vertex": False,
        },
        "fit": _fit_payload(options),
        "frames": [{"index": idx, "name": p.name, "path": str(p)} for idx, p in enumerate(frames)],
        "anchors": {k: v.model_dump() for k, v in anchors.items()},
        "backend_options": options.backend_options or {},
        "output": str(output),
    }
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    cmd = [*_default_backend_command(options), "--input", str(manifest), "--output", str(output)]
    stdout_log = work_dir / f"backend_stdout{file_suffix}.log"
    stderr_log = work_dir / f"backend_stderr{file_suffix}.log"
    if progress_cb:
        progress_cb(20, "Running backend")
    with (
        stdout_log.open("w", encoding="utf-8", errors="replace") as stdout_handle,
        stderr_log.open("w", encoding="utf-8", errors="replace") as stderr_handle,
    ):
        proc = subprocess.Popen(cmd, text=True, stdout=stdout_handle, stderr=stderr_handle)
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.is_cancelled:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    raise CancelledError("Auto-mask cancelled")
                if cancel is not None:
                    cancel.wait(0.1)
                else:
                    time.sleep(0.1)
        except BaseException:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            raise
    stdout = stdout_log.read_text(encoding="utf-8", errors="replace")
    stderr = stderr_log.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        detail = (stderr or stdout or "").strip()
        raise RuntimeError(f"auto-mask backend failed ({proc.returncode}): {detail}")
    if progress_cb:
        progress_cb(70, "Reading backend output")
    data = json.loads(output.read_text(encoding="utf-8"))
    if data.get("error"):
        raise RuntimeError(f"auto-mask backend error: {data['error']}")
    polygons: dict[str, PolygonData] = {}
    frame_meta: dict[str, dict[str, Any]] = {}
    raw_frames: dict[str, dict[str, Any]] = {}
    for rec in data.get("frames", []):
        frame_name = str(rec["frame"])
        raw_frames[frame_name] = dict(rec)
        frame_meta[frame_name] = {k: v for k, v in rec.items() if k not in {"vertices", "mask_rle"}}
        poly = _polygon_from_backend_record(rec, options)
        if poly is not None:
            polygons[frame_name] = poly
    return polygons, {
        "backend_output": str(output),
        "backend_stdout": str(stdout_log),
        "backend_stderr": str(stderr_log),
        "backend_report": {k: v for k, v in data.items() if k != "frames"},
        "frame_meta": frame_meta,
        "_raw_frames": raw_frames,
        "_artifacts": {
            manifest.name: manifest,
            output.name: output,
            f"stdout{file_suffix}.log": stdout_log,
            f"stderr{file_suffix}.log": stderr_log,
        },
    }


def _propagate(
    project_dir: Path,
    frames: list[Path],
    anchors: dict[str, PolygonData],
    options: AutoMaskOptions,
    cancel: CancelToken | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    file_suffix: str = "",
) -> tuple[dict[str, PolygonData], dict[str, Any]]:
    if options.backend == "fake":
        if progress_cb:
            progress_cb(40, "Propagating fake masks")
        return _fake_propagate(frames, anchors, options)
    return _subprocess_propagate(
        project_dir, frames, anchors, options, cancel, progress_cb, file_suffix
    )


def _report_records(
    frames: list[Path],
    anchors: dict[str, PolygonData],
    polygons: dict[str, PolygonData],
    backend_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    prev_metrics: dict | None = None
    frame_meta = (backend_meta or {}).get("frame_meta") or {}
    fit_meta = (backend_meta or {}).get("fit") or {}
    requested_fit_mode = fit_meta.get("mode")
    for frame in frames:
        source = "anchor" if frame.name in anchors else "propagated"
        poly = anchors.get(frame.name) if source == "anchor" else polygons.get(frame.name)
        meta = frame_meta.get(frame.name, {})
        if poly is None:
            failure = meta.get("failure")
            flags = ["missing"]
            if failure:
                flags.append(str(failure))
            records.append(
                {
                    "frame": frame.name,
                    "source": "missing",
                    "confidence": 0.0,
                    "needs_review": True,
                    "flags": flags,
                }
            )
            continue
        metrics = polygon_metrics(poly)
        flags = mask_quality_flags(metrics, prev_metrics)
        if meta.get("failure"):
            flags.append(str(meta["failure"]))
        confidence = meta.get("confidence")
        if confidence is None:
            confidence = 1.0 if source == "anchor" else (0.5 if flags else 0.9)
        records.append(
            {
                "frame": frame.name,
                "source": source,
                "confidence": float(confidence),
                "needs_review": bool(flags),
                "flags": flags,
                "fit_mode_requested": meta.get("fit_mode_requested", requested_fit_mode),
                "fit_mode_applied": meta.get("fit_mode_applied", requested_fit_mode),
                "canonical_vertex_count": int(poly.vertex_count),
                "raw_vertex_count": meta.get("raw_vertex_count"),
            }
        )
        prev_metrics = metrics
    return records


def _image_shape(frame: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(frame) as image:
        return int(image.height), int(image.width)


def _select_frame_range(
    frames: list[Path],
    frame_range: tuple[int, int] | None,
) -> tuple[list[Path], tuple[int, int] | None]:
    if frame_range is None:
        return frames, None
    start, stop = (int(frame_range[0]), int(frame_range[1]))
    if start < 0 or stop < start or stop >= len(frames):
        raise ValueError(f"frame_range must be an inclusive range within 0..{len(frames) - 1}")
    return frames[start : stop + 1], (start, stop)


def _copy_backend_artifacts(artifacts: dict[str, Path], candidate_dir: Path) -> None:
    """Copy the backend files of an inference, keyed by their name in the run."""
    backend_dir = candidate_dir / "backend"
    backend_dir.mkdir(parents=True, exist_ok=True)
    for name, source in artifacts.items():
        shutil.copy2(source, backend_dir / name)


def _persist_candidate_run(
    *,
    auto_store: AutoMaskStore,
    run_id: str,
    project_dir: Path,
    all_frames: list[Path],
    inferred_frames: list[Path],
    anchors: dict[str, PolygonData],
    anchor_specs: dict[str, dict[str, str]],
    polygons: dict[str, PolygonData],
    raw_frames: dict[str, dict[str, Any]],
    artifacts: dict[str, Path],
    workflow: dict[str, Any],
    options: AutoMaskOptions,
    parent_run_id: str | None,
    frame_range: tuple[int, int] | None,
) -> Path:
    """Store the masks and QC of an inference as a candidate run.

    With a parent run, frames that were not inferred are copied from it.
    """
    if not all_frames:
        raise ValueError("auto-mask requires at least one input frame")
    image_shape = _image_shape(all_frames[0])
    candidate_frames = all_frames if parent_run_id is not None else inferred_frames
    if parent_run_id is not None:
        parent_manifest = auto_store.load_manifest(parent_run_id)
        if parent_manifest.get("frame_names") != [frame.name for frame in all_frames]:
            raise ValueError("parent auto-mask run frame inventory does not match the project")
        if tuple(parent_manifest.get("image_shape", ())) != image_shape:
            raise ValueError("parent auto-mask run image shape does not match the project")

    run_dir = auto_store.create_run(
        run_id,
        [frame.name for frame in candidate_frames],
        image_shape,
        manifest={
            "project": str(project_dir.resolve()),
            "frames_dir": str(all_frames[0].parent.resolve()),
            "frame_paths": [str(frame.resolve()) for frame in candidate_frames],
            "anchors": sorted(anchors),
            "anchor_provenance": anchor_specs,
            "backend": options.backend,
            "checkpoint": options.checkpoint,
            "backend_options": options.backend_options or {},
            "fit": _fit_payload(options),
            "parent_run_id": parent_run_id,
            "frame_range": list(frame_range) if frame_range is not None else None,
            "disabled_frame_names": sorted(
                frame.name for frame in all_frames if _workflow_frame_disabled(workflow, frame.name)
            ),
        },
    )
    inferred_names = {frame.name for frame in inferred_frames}
    for frame in candidate_frames:
        if frame.name not in inferred_names:
            parent = auto_store.read_frame(
                parent_run_id or "", frame.name, expected_shape=image_shape
            )
            auto_store.write_frame(
                run_id,
                frame.name,
                parent.robot_mask,
                visibility=parent.visibility,
                source=parent.source,
                confidence=parent.confidence,
            )
            continue

        visibility = _workflow_frame_visibility(workflow, frame.name)
        anchor_spec = anchor_specs.get(frame.name)
        if visibility in {"absent", "skipped"}:
            mask = np.zeros(image_shape, dtype=bool)
        elif anchor_spec is not None and frame.name in anchors:
            mask = _polygon_mask(anchors[frame.name], image_shape)
        else:
            raw = raw_frames.get(frame.name, {})
            if raw.get("mask_rle"):
                mask = decode_mask_rle(raw["mask_rle"])
            else:
                polygon = polygons.get(frame.name)
                if polygon is None:
                    raise ValueError(f"backend produced no mask for {frame.name}")
                mask = _polygon_mask(polygon, image_shape)
        if mask.shape != image_shape:
            raise ValueError(
                f"backend mask for {frame.name} has shape {mask.shape}, expected {image_shape}"
            )
        meta = raw_frames.get(frame.name, {})
        confidence = meta.get("confidence")
        if confidence is None:
            confidence = 1.0 if anchor_spec is not None else 0.5
        auto_store.write_frame(
            run_id,
            frame.name,
            mask,
            visibility=visibility,
            source=anchor_spec["source"] if anchor_spec is not None else options.backend,
            confidence=float(confidence),
        )

    stored_frames = [
        auto_store.read_frame(run_id, frame.name, expected_shape=image_shape)
        for frame in candidate_frames
    ]
    raw_qa = assess_mask_sequence(
        [
            QAMaskFrame(
                name=frame.frame_name,
                mask=frame.robot_mask,
                visibility=(
                    "skipped"
                    if _workflow_frame_disabled(workflow, frame.frame_name)
                    else frame.visibility
                ),
                confidence=frame.confidence,
            )
            for frame in stored_frames
        ],
        expected_shape=image_shape,
    )
    stored_by_name = {frame.frame_name: frame for frame in stored_frames}
    ordered_records = []
    for metric in raw_qa.frames:
        stored = stored_by_name[metric.name]
        ordered_records.append(
            {
                "frame": metric.name,
                "source": stored.source,
                "visibility": stored.visibility,
                "disabled": _workflow_frame_disabled(workflow, metric.name),
                "confidence": metric.confidence,
                "status": metric.severity,
                "hard_failure": metric.severity == "failure",
                "needs_review": metric.severity != "pass",
                "flags": list(metric.flags),
                "area": metric.area,
                "centroid": list(metric.centroid) if metric.centroid is not None else None,
                "component_count": metric.component_count,
                "largest_component_fraction": metric.largest_component_fraction,
                "adjacent_iou": metric.adjacent_iou,
                "edge_contacts": list(metric.edge_contacts),
                "anomaly_score": metric.anomaly_score,
            }
        )
    qc = {
        "status": "review_required"
        if any(record.get("needs_review") for record in ordered_records)
        else "ready_to_accept",
        "hard_failures": raw_qa.failure_count,
        "needs_review_count": sum(1 for record in ordered_records if record.get("needs_review")),
        "frames": ordered_records,
        "review_intervals": [
            {
                "start_index": interval.start_index,
                "end_index": interval.end_index,
                "severity": interval.severity,
                "representative_frames": list(interval.representative_frames),
            }
            for interval in raw_qa.intervals
        ],
    }
    auto_store.finalize_run(run_id, qc, status="candidate")
    _copy_backend_artifacts(artifacts, run_dir)
    return run_dir


def run_auto_mask(
    project_path: str | Path,
    *,
    backend: str = "sam2",
    backend_command: str | None = None,
    checkpoint: str = "",
    overwrite: bool = False,
    backend_options: dict[str, Any] | None = None,
    fit_mode: str | None = None,
    edge_simplify_tolerance: float = 2.0,
    edge_max_vertices: int = 128,
    box_method: str | None = None,
    frame_range: tuple[int, int] | None = None,
    parent_run_id: str | None = None,
    run_id: str | None = None,
    cancel: CancelToken | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Propagate anchor masks, save the polygons and record a candidate run.

    ``frame_range`` holds inclusive frame positions and requires
    ``parent_run_id``. The project annotation and the report are updated before
    the run is accepted; anchor polygons are kept unless ``overwrite`` is set.
    Return a summary of the run.
    """
    project_dir = Path(project_path)
    policy_fit_mode, policy_box_method = project_auto_mask_policy(project_dir)
    options = AutoMaskOptions(
        backend=backend,
        backend_command=backend_command,
        checkpoint=checkpoint,
        overwrite=overwrite,
        backend_options=backend_options,
        fit_mode=fit_mode or policy_fit_mode,
        edge_simplify_tolerance=edge_simplify_tolerance,
        edge_max_vertices=edge_max_vertices,
        box_method=box_method or policy_box_method,
    )
    _validate_fit_options(options)
    store = FileSessionStore.open(project_dir)
    auto_store = AutoMaskStore(project_dir)
    workflow: dict[str, Any] = {}
    try:
        project = store.project
        if progress_cb:
            progress_cb(5, "Scanning frames")
        if cancel is not None:
            cancel.check()
        all_frames = scan_frames(Path(project.data.frames_dir), project.data.pattern)
        frames, normalized_range = _select_frame_range(all_frames, frame_range)
        if normalized_range is not None and parent_run_id is None:
            raise ValueError("frame_range requires parent_run_id for a complete candidate run")

        existing_workflow = auto_store.load_workflow()
        if existing_workflow is None:
            anchors = _anchor_polygons(store.annotation)
            anchor_specs = {
                name: {"source": "manual_anchor", "visibility": "present"} for name in anchors
            }
            workflow = auto_store.initialize_workflow({"status": "idle", "anchors": anchor_specs})
        else:
            workflow = existing_workflow
            anchor_specs = _workflow_anchor_specs(workflow)
            anchors = _anchor_polygons(store.annotation, set(anchor_specs))
            missing = sorted(set(anchor_specs) - set(anchors))
            if missing:
                raise ValueError(
                    f"workflow anchor polygons are absent from annotations; first={missing[:5]}"
                )
        frame_names = {frame.name for frame in frames}
        anchors = {name: poly for name, poly in anchors.items() if name in frame_names}
        if not anchors:
            raise ValueError(
                "auto-mask requires at least one explicit present/partial manual anchor "
                "within the inference range"
            )
        candidate_run_id = run_id or (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:8]
        )
        workflow = dict(workflow)
        workflow.update(
            {
                "status": "inferring" if parent_run_id is None else "reinferring",
                "candidate_run_id": candidate_run_id,
                "anchors": anchor_specs,
            }
        )
        auto_store.save_workflow(workflow)
        if progress_cb:
            progress_cb(10, f"Found {len(anchors)} anchors")
        if cancel is not None:
            cancel.check()
        propagated, backend_meta = _propagate_visible_segments(
            project_dir,
            frames,
            anchors,
            workflow,
            options,
            cancel,
            progress_cb,
        )
        raw_frames = backend_meta.pop("_raw_frames")
        artifacts = backend_meta.pop("_artifacts")
        backend_meta["fit"] = _fit_payload(options)
        if cancel is not None:
            cancel.check()
        if progress_cb:
            progress_cb(80, "Writing annotations")
        # Inference takes long; read the annotation again to keep edits saved meanwhile.
        annotation_path = project_dir / "annotations" / "default.json"
        annotation = load_annotation(annotation_path)
        for frame in frames:
            if frame.name in anchors and not overwrite:
                annotation.frame_polygons[frame.name] = [anchors[frame.name]]
            elif frame.name in propagated:
                annotation.frame_polygons[frame.name] = [_canonical_body(propagated[frame.name])]
        save_annotation(annotation_path, annotation)
        records = _report_records(frames, anchors, propagated, backend_meta)
        report = {
            "created": datetime.now(UTC).isoformat(),
            "backend": backend,
            "checkpoint": checkpoint,
            "fit": _fit_payload(options),
            "anchors": sorted(anchors),
            "frames_total": len(frames),
            "frames_written": sum(1 for f in frames if f.name in propagated or f.name in anchors),
            "needs_review_count": sum(1 for r in records if r["needs_review"]),
            "backend_meta": backend_meta,
            "frames": records,
        }
        report_path = project_dir / "annotations" / "auto_mask_report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        run_dir = _persist_candidate_run(
            auto_store=auto_store,
            run_id=candidate_run_id,
            project_dir=project_dir,
            all_frames=all_frames,
            inferred_frames=frames,
            anchors=anchors,
            anchor_specs=anchor_specs,
            polygons=propagated,
            raw_frames=raw_frames,
            artifacts=artifacts,
            workflow=workflow,
            options=options,
            parent_run_id=parent_run_id,
            frame_range=normalized_range,
        )
        candidate_qc = auto_store.load_qc(candidate_run_id)
        workflow.update(
            {
                "status": "review_required"
                if candidate_qc["needs_review_count"]
                else "ready_to_accept",
                "candidate_run_id": candidate_run_id,
                "anchors": anchor_specs,
            }
        )
        auto_store.save_workflow(workflow)
        if progress_cb:
            progress_cb(100, "Auto-mask complete")
        return {
            "project": str(project_dir),
            "backend": backend,
            "fit_mode": options.fit_mode,
            "box_method": options.box_method,
            "frames_total": len(frames),
            "frames_written": report["frames_written"],
            "needs_review_count": report["needs_review_count"],
            "report": str(report_path),
            "candidate_run_id": candidate_run_id,
            "candidate_run": str(run_dir),
            "candidate_status": "candidate",
        }
    except CancelledError:
        if workflow:
            workflow = dict(workflow)
            workflow["status"] = "cancelled"
            auto_store.save_workflow(workflow)
        raise
    except Exception as exc:
        if workflow:
            workflow = dict(workflow)
            workflow["status"] = "failed"
            workflow["last_error"] = str(exc)
            auto_store.save_workflow(workflow)
        raise
    finally:
        store.close()


def refit_cached_masks(
    project_path: str | Path,
    *,
    backend_output: str | Path | None = None,
    fit_mode: str | None = None,
    edge_simplify_tolerance: float = 2.0,
    edge_max_vertices: int = 128,
    box_method: str | None = None,
) -> dict[str, Any]:
    """Refit polygons from cached backend RLE masks without running the model.

    The annotation and the report are rewritten; manual anchor polygons are left
    untouched, and frames marked absent or skipped are left out. Raise ValueError
    if any other frame lacks a usable cached mask.
    """
    project_dir = Path(project_path)
    policy_fit_mode, policy_box_method = project_auto_mask_policy(project_dir)
    options = AutoMaskOptions(
        fit_mode=fit_mode or policy_fit_mode,
        edge_simplify_tolerance=edge_simplify_tolerance,
        edge_max_vertices=edge_max_vertices,
        box_method=box_method or policy_box_method,
    )
    _validate_fit_options(options)
    output_path = (
        Path(backend_output)
        if backend_output
        else (project_dir / "annotations" / "auto_mask_backend" / "output.json")
    )
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if payload.get("error"):
        raise ValueError(f"cached backend output contains an error: {payload['error']}")
    cached = {str(rec.get("frame", "")): rec for rec in payload.get("frames", [])}

    store = FileSessionStore.open(project_dir)
    try:
        workflow = AutoMaskStore(project_dir).load_workflow() or {}
        frames = [
            frame
            for frame in scan_frames(
                Path(store.project.data.frames_dir), store.project.data.pattern
            )
            if _workflow_frame_visibility(workflow, frame.name) not in {"absent", "skipped"}
        ]
        # The annotation file also holds propagated polygons, so only the
        # backend records tell which frames are manual anchors.
        anchor_names = {name for name, rec in cached.items() if rec.get("source") == "anchor"}
        current_bodies = _anchor_polygons(store.annotation)
        anchors = {name: current_bodies[name] for name in anchor_names if name in current_bodies}
        missing_anchors = sorted(anchor_names - set(anchors))
        if missing_anchors:
            raise ValueError(
                f"cached anchor polygons are absent from annotations; first={missing_anchors[:5]}"
            )
        propagated: dict[str, PolygonData] = {}
        frame_meta: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for frame in frames:
            if frame.name in anchors:
                continue
            rec = cached.get(frame.name)
            if not rec or not rec.get("mask_rle"):
                missing.append(frame.name)
                continue
            mask = decode_mask_rle(rec["mask_rle"])
            poly = (
                mask_to_box_polygon(mask, method=options.box_method)
                if options.fit_mode == "box"
                else mask_to_body_polygon(
                    mask,
                    tolerance=options.edge_simplify_tolerance,
                    max_vertices=options.edge_max_vertices,
                )
            )
            if poly is None:
                missing.append(frame.name)
                continue
            propagated[frame.name] = poly
            frame_meta[frame.name] = {
                "confidence": rec.get("confidence", 0.9),
                "source": "cached_rle_refit",
                "fit_mode_requested": options.fit_mode,
                "fit_mode_applied": options.fit_mode,
                "canonical_vertex_count": poly.vertex_count,
                "raw_vertex_count": rec.get("raw_vertex_count"),
            }
        if missing:
            raise ValueError(
                f"cached output lacks usable masks for {len(missing)} frames; first={missing[:5]}"
            )
        for frame in frames:
            if frame.name in anchors:
                store.annotation.frame_polygons[frame.name] = [anchors[frame.name]]
            else:
                store.annotation.frame_polygons[frame.name] = [
                    _canonical_body(propagated[frame.name])
                ]
        save_annotation(project_dir / "annotations" / "default.json", store.annotation)
        backend_meta = {
            "backend_output": str(output_path),
            "backend_report": {key: value for key, value in payload.items() if key != "frames"},
            "frame_meta": frame_meta,
            "fit": _fit_payload(options),
            "cached_rle": True,
        }
        records = _report_records(frames, anchors, propagated, backend_meta)
        report_path = project_dir / "annotations" / "auto_mask_report.json"
        report_path.write_text(
            json.dumps(
                {
                    "created": datetime.now(UTC).isoformat(),
                    "backend": "cached_sam2_rle",
                    "checkpoint": payload.get("backend_meta", {})
                    .get("options", {})
                    .get("checkpoint", ""),
                    "fit": _fit_payload(options),
                    "anchors": sorted(anchors),
                    "frames_total": len(frames),
                    "frames_written": len(frames),
                    "needs_review_count": sum(1 for record in records if record["needs_review"]),
                    "backend_meta": backend_meta,
                    "frames": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "project": str(project_dir),
            "backend": "cached_sam2_rle",
            "fit_mode": options.fit_mode,
            "box_method": options.box_method,
            "frames_total": len(frames),
            "frames_written": len(frames),
            "needs_review_count": sum(1 for record in records if record["needs_review"]),
            "report": str(report_path),
        }
    finally:
        store.close()
