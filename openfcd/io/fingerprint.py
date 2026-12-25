"""Fingerprints used to detect results computed from outdated inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openfcd.io.annotation import AnnotationSchema
    from openfcd.io.project import ProjectModel


def annotation_compute_payload(annotation: AnnotationSchema | None) -> dict[str, Any] | None:
    """Return the annotation fields consumed by the compute pipeline.

    Review metadata, wave segments and profile display state are excluded:
    changing them must not invalidate the height field.
    """
    if annotation is None:
        return None

    payload: dict[str, Any] = {}
    if not annotation.roi.is_empty:
        payload["roi"] = annotation.roi.model_dump()

    has_masks = bool(annotation.polygons or annotation.frame_polygons)
    has_nondefault_dilation = annotation.dilate_cells != 3.0 or annotation.cell_mm != 1.2
    if has_masks:
        payload["polygons"] = [polygon.model_dump() for polygon in annotation.polygons]
        payload["frame_polygons"] = {
            frame: [polygon.model_dump() for polygon in polygons]
            for frame, polygons in annotation.frame_polygons.items()
        }
    if has_masks or has_nondefault_dilation:
        payload["dilate_cells"] = annotation.dilate_cells
        payload["cell_mm"] = annotation.cell_mm

    return payload or None


def compute_fingerprint(
    project: ProjectModel,
    annotation: AnnotationSchema | None = None,
    project_dir: Path | None = None,
    *,
    mask_run_id: str | None = None,
) -> str:
    """Hash geometry, processing, reference, annotations and automatic masks.

    In automatic mask mode, ``mask_run_id`` names the mask run used; by default it
    is the active one of the project in ``project_dir``. The serialization is kept
    stable so that stored fingerprints remain valid; inputs that have no effect on
    the results add nothing to it.
    """
    payload = json.dumps(project.geometry.model_dump(), sort_keys=True) + json.dumps(
        project.process.model_dump(), sort_keys=True
    )
    reference = project.reference
    active_id = str(getattr(reference, "active_id", "") or "")
    if active_id:
        candidates = list(getattr(reference, "candidates", []) or [])
        active = next((item for item in candidates if item.get("id") == active_id), {})
        payload += json.dumps(
            {
                "active_reference": active_id,
                "array_sha256": active.get("graph", {}).get("array_sha256")
                or active.get("artifacts", {}).get("array"),
            },
            sort_keys=True,
        )
    elif reference.source:
        payload += json.dumps({"legacy_reference": reference.source}, sort_keys=True)
    annotation_payload = annotation_compute_payload(annotation)
    if annotation_payload is not None:
        payload += json.dumps(annotation_payload, sort_keys=True)
    if project.mask.mode == "auto":
        if mask_run_id is None and project_dir:
            from openfcd.io.auto_mask_store import AutoMaskStore

            mask_run_id = (AutoMaskStore(project_dir).load_active() or {}).get("run_id")
        payload += json.dumps({"auto_mask_run": mask_run_id})
    return hashlib.sha256(payload.encode()).hexdigest()
