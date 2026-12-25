"""Summaries of per-frame calibration for run manifests and batch metadata."""

from __future__ import annotations

import json

import numpy as np

from openfcd.io.project import ProjectModel


def _calibration_summary(frame_calibrations: list[dict] | None) -> dict:
    valid = [
        c
        for c in (frame_calibrations or [])
        if c.get("pixel_per_mm") is not None and float(c.get("pixel_per_mm", 0.0)) > 0
    ]
    if not valid:
        return {"calibration_status": "missing"}
    px = np.asarray([float(c["pixel_per_mm"]) for c in valid], dtype=np.float64)
    first = valid[0]
    calibration = {
        "pixel_per_mm_median": float(np.nanmedian(px)),
        "pixel_per_mm_min": float(np.nanmin(px)),
        "pixel_per_mm_max": float(np.nanmax(px)),
        "pattern_period_mm": float(first["pattern_period_mm"]),
        "checker_cell_mm": float(first.get("checker_cell_mm", first["pattern_period_mm"])),
        "checker_cell_semantics": "single checker cell side length, not full black-white cycle",
        "alpha": float(first["alpha"]),
        "h_p_eff_mm": float(first["h_p_eff_mm"]),
        "eta_unit": "mm",
        "spatial_calibration_source": "carrier_detected",
        "n_calibrated_frames": len(valid),
    }
    return {
        "calibration_status": "ok",
        "pixel_per_mm_median": calibration["pixel_per_mm_median"],
        "calibration": calibration,
    }


def _batch_calibration_meta(frame_calibrations: list[dict] | None) -> dict:
    summary = _calibration_summary(frame_calibrations)
    if summary.get("calibration_status") != "ok":
        return {"calibration_status": "missing"}
    calibration = summary["calibration"]
    return {
        "calibration_status": "ok",
        "pixel_per_mm_median": calibration["pixel_per_mm_median"],
        "pixel_per_mm_min": calibration["pixel_per_mm_min"],
        "pixel_per_mm_max": calibration["pixel_per_mm_max"],
        "calibration_json": json.dumps(calibration, sort_keys=True),
    }


def build_run_manifest(
    project: ProjectModel,
    run_id: str,
    frames_filter,
    workers: int,
    status: str,
    ctx: dict,
) -> dict:
    """Assemble the manifest recorded for a run."""
    manifest = {
        "project_name": project.name,
        "run_id": run_id,
        "frames_filter": frames_filter,
        "workers": workers,
        "effective_workers": ctx.get("effective_workers", 1),
        "worker_selection": ctx.get("worker_selection", "heuristic"),
        "worker_profile_path": ctx.get("worker_profile_path"),
        "execution_backend": ctx.get("execution_backend", "cpu_serial"),
        "reference_precompute": bool(ctx.get("reference_precompute", False)),
        "result_storage_compression": ctx.get("result_storage_compression", "none"),
        "result_storage_compression_level": ctx.get("result_storage_compression_level", 0),
        "result_storage_dtype": ctx.get("result_storage_dtype", "float64"),
        "qc_map_policy": ctx.get("qc_map_policy", "all"),
        "qc_map_samples": ctx.get("qc_map_samples", 0),
        "status": status,
    }
    if "config_fingerprint" in ctx:
        manifest["config_fingerprint"] = ctx["config_fingerprint"]
    summary = _calibration_summary(ctx.get("frame_calibrations", []))
    manifest["calibration_status"] = summary["calibration_status"]
    if summary.get("calibration_status") == "ok":
        manifest["pixel_per_mm_median"] = summary["pixel_per_mm_median"]
        manifest["calibration"] = summary["calibration"]
    return manifest
