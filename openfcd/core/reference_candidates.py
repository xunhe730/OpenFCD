"""Versioned, project-local reference image candidates.

A candidate is a directory holding a float64 array, preview, optional coverage
mask and manifest; an existing candidate is never rebuilt in place. Activating
one only updates the project settings, so provenance stays inspectable and
workers do not rebuild the reference for every frame.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_dir(project_dir: Path, candidate_id: str) -> Path:
    return project_dir / "references" / candidate_id


def candidate_path(project_dir: Path, candidate: dict) -> Path:
    """Return the path of the candidate's reference array."""
    # Manifests must be portable between Windows and POSIX, so backslashes in
    # stored paths are read as separators.
    return project_dir / Path(str(candidate["artifacts"]["array"]).replace("\\", "/"))


def candidate_review_status(candidate: dict) -> str:
    """Return the human-review state, which is separate from the candidate status."""
    review = candidate.get("review")
    if isinstance(review, dict):
        return str(review.get("status") or "pending")
    if candidate.get("kind") == "legacy":
        return "legacy"
    return "pending"


def candidate_is_approved(candidate: dict) -> bool:
    return candidate_review_status(candidate) == "approved"


def approve_candidate(candidate: dict, *, note: str = "") -> None:
    """Record the human approval required before a derived candidate can be activated."""
    candidate["review"] = {
        "status": "approved",
        "approved_at": datetime.now(UTC).isoformat(),
        "note": note,
    }
    if candidate.get("status") == "pending_review":
        candidate["status"] = "reviewed"


def activate_candidate(project, candidate_id: str) -> dict:
    """Make an approved or legacy candidate the active reference of the project."""
    candidates = list(getattr(project.reference, "candidates", []) or [])
    candidate = next((item for item in candidates if item.get("id") == candidate_id), None)
    if candidate is None:
        raise ValueError(f"Unknown reference candidate: {candidate_id}")
    if candidate.get("kind") != "legacy" and not candidate_is_approved(candidate):
        raise ValueError(
            f"Reference candidate '{candidate_id}' has not been approved yet; "
            "approve it before activation."
        )
    project.reference.active_id = candidate_id
    project.reference.mode = "use_existing"
    project.reference.source = str(candidate["artifacts"]["array"]).replace("\\", "/")
    for item in candidates:
        if item is candidate:
            item["status"] = "active"
        elif item.get("status") == "active":
            item["status"] = "legacy" if item.get("kind") == "legacy" else "reviewed"
    return candidate


def load_active_candidate(project, project_dir: Path) -> tuple[np.ndarray, dict] | None:
    """Return ``(image, candidate)`` for the active candidate.

    Returns ``None`` if no candidate is active or the active one is legacy.
    """
    active_id = str(getattr(project.reference, "active_id", "") or "")
    candidates = list(getattr(project.reference, "candidates", []) or [])
    candidate = next((item for item in candidates if item.get("id") == active_id), None)
    if candidate is None:
        return None
    if candidate.get("kind") == "legacy":
        return None
    path = candidate_path(project_dir, candidate)
    if path.suffix.lower() == ".npy":
        return np.load(path), candidate
    from openfcd.pipeline.compute import load_gray

    return load_gray(path), candidate


def ensure_legacy_candidate(project, project_dir: Path) -> bool:
    """Register a bare ``reference.source`` as a candidate without copying it.

    Returns ``True`` if the project changed and should be saved. Projects also
    load without this step, so read-only use keeps working.
    """
    ref = project.reference
    if getattr(ref, "candidates", None):
        return False
    source = str(getattr(ref, "source", "") or "")
    if not source:
        return False
    ref.candidates = [
        {
            "id": "legacy",
            "kind": "legacy",
            "label": Path(source).name,
            "artifacts": {"array": source, "preview": source},
            "status": "legacy",
            "review": {"status": "legacy"},
            "graph": {"nodes": [{"kind": "legacy_source", "source": source}]},
        }
    ]
    ref.active_id = "legacy"
    return True


def _preview(array: np.ndarray) -> np.ndarray:
    """Return an 8-bit image stretched between the 0.1 % and 99.9 % quantiles."""
    lo, hi = np.quantile(array, [0.001, 0.999])
    return np.clip((array - lo) / max(hi - lo, 1e-12) * 255.0, 0, 255).astype(np.uint8)


def _mask_for_frame(frame: np.ndarray, frame_name: str, annotation, pad_px: int) -> np.ndarray:
    """Return the padded body mask of a frame, or raise if it has no body polygon."""
    from skimage.draw import polygon as draw_polygon
    from skimage.morphology import dilation, disk

    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    vertices = resolve_body_polygon_for_frame(annotation, frame_idx=None, frame_name=frame_name)
    if vertices is None:
        raise ValueError(f"Frame {frame_name} has no body mask")
    # Dilate only within the padded bounding box; full-frame dilation is too
    # slow for long sequences.
    points = np.asarray(vertices, dtype=float)
    r0 = max(0, int(np.floor(points[:, 0].min())) - pad_px - 2)
    r1 = min(frame.shape[0], int(np.ceil(points[:, 0].max())) + pad_px + 3)
    c0 = max(0, int(np.floor(points[:, 1].min())) - pad_px - 2)
    c1 = min(frame.shape[1], int(np.ceil(points[:, 1].max())) + pad_px + 3)
    local = np.zeros((r1 - r0, c1 - c0), dtype=bool)
    rr, cc = draw_polygon(points[:, 0] - r0, points[:, 1] - c0, shape=local.shape)
    local[rr, cc] = True
    if pad_px:
        local = dilation(local, disk(pad_px))
    output = np.zeros(frame.shape, dtype=bool)
    output[r0:r1, c0:c1] = local
    return output


def _edge_residual_threshold(reference: np.ndarray) -> float:
    """Return the smallest intensity deviation that counts as an occluder."""
    lo, hi = np.quantile(reference, [0.05, 0.95])
    # Eight gray levels of an 8-bit image; color images are loaded as 0-1.
    floor = 8.0 if reference.max() > 1.5 else 8.0 / 255.0
    return max(floor, 0.45 * float(hi - lo))


def _edge_residual_mask(
    frame: np.ndarray,
    provisional_reference: np.ndarray,
    body_mask: np.ndarray,
    *,
    pad_px: int,
    threshold: float,
) -> np.ndarray:
    """Find large moving occluders that enter through an image edge.

    Cables and support hardware outside the body mask would survive a masked mean.
    This compares a frame with a first-pass mean and keeps only large connected
    residuals that touch the frame boundary. Wave-induced checkerboard
    displacement gives small alternating residuals, which are not selected.
    """
    from scipy.ndimage import find_objects, label
    from skimage.morphology import dilation, disk

    frame = np.asarray(frame, dtype=np.float64)
    reference = np.asarray(provisional_reference, dtype=np.float64)
    residual = np.abs(frame - reference) > threshold
    residual &= ~body_mask

    out = np.zeros_like(residual, dtype=bool)
    min_area = 64
    min_extent = 24
    height, width = residual.shape
    band = min(max(64, min(height, width) // 8), 192)
    # Only edge-connected components qualify, so label four narrow border
    # strips instead of the full image. 8-connectivity keeps a bright object
    # connected across the checkerboard cells it covers.
    strips = (
        (residual[:band, :], 0, 0, "top"),
        (residual[height - band :, :], height - band, 0, "bottom"),
        (residual[:, :band], 0, 0, "left"),
        (residual[:, width - band :], 0, width - band, "right"),
    )
    for strip, row_offset, col_offset, edge in strips:
        labels, count = label(strip, structure=np.ones((3, 3), dtype=bool))
        if not count:
            continue
        areas = np.bincount(labels.ravel())
        for index, component in enumerate(find_objects(labels), start=1):
            if component is None or areas[index] < min_area:
                continue
            rows, cols = component
            touches = {
                "top": rows.start == 0,
                "bottom": rows.stop == strip.shape[0],
                "left": cols.start == 0,
                "right": cols.stop == strip.shape[1],
            }[edge]
            if not touches or max(rows.stop - rows.start, cols.stop - cols.start) < min_extent:
                continue
            local = labels[component] == index
            target = out[
                row_offset + rows.start : row_offset + rows.stop,
                col_offset + cols.start : col_offset + cols.stop,
            ]
            target |= local

    if out.any():
        # Occluders often have an unsaturated halo. The dilation radius stays
        # well below the body padding so that a thin line at the border does
        # not become a wide excluded strip.
        rows, cols = np.where(out)
        radius = max(2, min(8, pad_px // 4))
        r0 = max(0, int(rows.min()) - radius)
        r1 = min(height, int(rows.max()) + radius + 1)
        c0 = max(0, int(cols.min()) - radius)
        c1 = min(width, int(cols.max()) + radius + 1)
        out[r0:r1, c0:c1] = dilation(out[r0:r1, c0:c1], disk(radius))
    return out


def frames_missing_body_masks(frame_paths: Iterable[Path], annotation) -> list[Path]:
    """Return the frames that have no body polygon.

    :func:`build_masked_mean` requires a polygon for every frame.
    """
    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    return [
        path
        for path in frame_paths
        if resolve_body_polygon_for_frame(annotation, frame_idx=None, frame_name=path.name) is None
    ]


def _carrier_envelope_reconstruct(reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill coverage holes by inpainting the carrier envelopes, not the raw image."""
    from scipy.fft import fft2, ifft2
    from scipy.ndimage import gaussian_filter
    from skimage.morphology import dilation, disk
    from skimage.restoration import inpaint_biharmonic

    from openfcd.core.fcd import calculate_carriers
    from openfcd.core.inpaint import intensity_match

    if not mask.any():
        return reference
    bg = gaussian_filter(reference, sigma=max(100.0, max(reference.shape) * 0.06))
    ratio = reference / np.maximum(bg, 1e-6)
    factor = float(bg.mean() / ratio.mean())
    flat = ratio * factor
    carriers = calculate_carriers(flat - flat.mean())
    rr, cc = np.where(mask)
    margin = 45
    r0, r1 = max(0, int(rr.min()) - margin), min(mask.shape[0], int(rr.max()) + margin + 1)
    c0, c1 = max(0, int(cc.min()) - margin), min(mask.shape[1], int(cc.max()) + margin + 1)
    crop_mask = mask[r0:r1, c0:c1]
    yy, xx = np.indices(flat.shape)
    image_fft = fft2(flat - flat.mean())
    reconstruction = np.zeros_like(flat)
    for carrier in carriers:
        component = ifft2(image_fft * carrier.mask)
        wave = np.exp(1j * (carrier.k_loc[0] * yy + carrier.k_loc[1] * xx))
        envelope = component / wave
        crop = envelope[r0:r1, c0:c1]
        real = inpaint_biharmonic(crop.real, crop_mask, channel_axis=None)
        imag = inpaint_biharmonic(crop.imag, crop_mask, channel_axis=None)
        envelope = envelope.copy()
        envelope[r0:r1, c0:c1] = real + 1j * imag
        reconstruction += 2.0 * (envelope * wave).real
    synthetic = reconstruction + flat.mean()
    surround = dilation(mask, disk(30)) & ~mask
    clean = flat.copy()
    clean[mask] = intensity_match(synthetic[mask], flat[surround], synthetic[surround])
    return clean * bg / factor


def build_masked_mean(
    frame_paths: Iterable[Path],
    annotation,
    *,
    pad_px: int,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Average frames in constant memory, excluding each frame's occlusion mask.

    A second pass also removes occluders that enter from the image edges.
    Returns ``(reference, coverage_mask, statistics)``; ``coverage_mask`` marks
    pixels with too few valid frames, which are filled from the carriers.
    ``progress`` receives ``(frames_done, total)``.
    """
    from openfcd.pipeline.compute import load_gray

    paths = list(frame_paths)
    if not paths:
        raise ValueError("Reference build requires at least one source frame")
    total: np.ndarray | None = None
    count: np.ndarray | None = None
    expected_shape: tuple[int, int] | None = None
    sources: list[dict] = []
    for index, path in enumerate(paths):
        image = load_gray(path)
        if expected_shape is None:
            expected_shape = tuple(image.shape)
            total = np.zeros(expected_shape, dtype=np.float64)
            count = np.zeros(expected_shape, dtype=np.uint32)
        if tuple(image.shape) != expected_shape:
            raise ValueError(f"Reference source shape mismatch: {path.name}")
        mask = _mask_for_frame(image, path.name, annotation, pad_px)
        valid = ~mask
        assert total is not None and count is not None
        total[valid] += image[valid]
        count[valid] += 1
        sources.append(
            {"name": path.name, "sha256": _sha256_file(path), "masked_fraction": float(mask.mean())}
        )
        if progress:
            # The two passes share one progress scale, so the first ends halfway.
            progress((index + 1) // 2, len(paths))
    assert total is not None and count is not None
    provisional = total / np.maximum(count, 1)
    edge_threshold = _edge_residual_threshold(provisional)
    edge_occluder_pixels = 0
    edge_occluder_frames = 0
    # The second pass subtracts edge occluders found against the provisional
    # mean from the accumulators, keeping memory constant.
    for index, path in enumerate(paths):
        image = load_gray(path)
        if tuple(image.shape) != expected_shape:
            raise ValueError(f"Reference source shape mismatch: {path.name}")
        body_mask = _mask_for_frame(image, path.name, annotation, pad_px)
        edge_mask = _edge_residual_mask(
            image,
            provisional,
            body_mask,
            pad_px=pad_px,
            threshold=edge_threshold,
        )
        if edge_mask.any():
            total[edge_mask] -= image[edge_mask]
            count[edge_mask] -= 1
            edge_occluder_pixels += int(edge_mask.sum())
            edge_occluder_frames += 1
        if progress:
            progress((len(paths) + index + 1) // 2, len(paths))
    minimum = min(len(paths), max(5, int(np.ceil(len(paths) * 0.05))))
    coverage_mask = count < minimum
    if coverage_mask.all():
        raise ValueError(
            f"No pixel is visible in at least {minimum} of the {len(paths)} source frames; "
            "check the body masks."
        )
    raw = total / np.maximum(count, 1)
    # Neutral fill for the carrier detection; these pixels are reconstructed next.
    if coverage_mask.any():
        raw[coverage_mask] = float(np.median(raw[~coverage_mask]))
    clean = _carrier_envelope_reconstruct(raw, coverage_mask)
    return (
        clean,
        coverage_mask,
        {
            "source_count": len(paths),
            "minimum_valid_count": minimum,
            "coverage_fraction": float(coverage_mask.mean()),
            "edge_occluder_frames": edge_occluder_frames,
            "edge_occluder_fraction": edge_occluder_pixels / float(len(paths) * raw.size),
            "sources": sources,
        },
    )


def write_candidate(
    project_dir: Path,
    *,
    candidate_id: str,
    label: str,
    kind: str,
    array: np.ndarray,
    mask: np.ndarray | None,
    graph: dict,
    status: str = "pending_review",
) -> dict:
    """Write a new candidate to disk and return its project record.

    Raises ``FileExistsError`` if the candidate directory already exists, and
    ``ValueError`` if the ID would place it outside ``references/``.
    """
    from skimage.io import imsave

    id_path = Path(candidate_id)
    if not id_path.parts or id_path.is_absolute() or ".." in id_path.parts:
        raise ValueError(f"Invalid reference candidate ID: {candidate_id!r}")
    directory = _candidate_dir(project_dir, candidate_id)
    if directory.exists():
        raise FileExistsError(f"Reference candidate already exists: {candidate_id}")
    directory.mkdir(parents=True)
    array_path = directory / "reference.npy"
    preview_path = directory / "preview.png"
    np.save(array_path, array.astype(np.float64, copy=False))
    imsave(preview_path, _preview(array), check_contrast=False)
    artifacts = {
        "array": array_path.relative_to(project_dir).as_posix(),
        "preview": preview_path.relative_to(project_dir).as_posix(),
    }
    if mask is not None:
        mask_path = directory / "coverage_mask.png"
        imsave(mask_path, (mask.astype(np.uint8) * 255), check_contrast=False)
        artifacts["coverage_mask"] = mask_path.relative_to(project_dir).as_posix()
    manifest = {
        "schema_version": 1,
        "id": candidate_id,
        "label": label,
        "kind": kind,
        "created": datetime.now(UTC).isoformat(),
        "artifacts": artifacts,
        "graph": graph,
        "array_sha256": _sha256_file(array_path),
    }
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    artifacts["manifest"] = manifest_path.relative_to(project_dir).as_posix()
    return {
        "id": candidate_id,
        "label": label,
        "kind": kind,
        "artifacts": artifacts,
        "status": status,
        "review": {"status": "pending"},
        "graph": graph,
    }


def register_candidate(project, candidate: dict) -> None:
    """Append a candidate to the project, rejecting duplicate ids."""
    candidates = list(getattr(project.reference, "candidates", []) or [])
    if any(item.get("id") == candidate["id"] for item in candidates):
        raise ValueError(f"Reference candidate already exists: {candidate['id']}")
    candidates.append(candidate)
    project.reference.candidates = candidates


def assess_candidate(project_dir: Path, candidate: dict, evaluation_paths: list[Path]) -> dict:
    """Write an advisory report comparing carrier periods with evaluation frames.

    The report informs human review and does not block activation. Its status and
    path are also stored in ``candidate["compatibility"]``.
    """
    from openfcd.core.fcd import calculate_carriers
    from openfcd.core.flatfield import flatfield_normalize
    from openfcd.pipeline.compute import load_gray

    reference = np.load(candidate_path(project_dir, candidate))
    ref_carriers = calculate_carriers(
        flatfield_normalize(reference) - flatfield_normalize(reference).mean()
    )
    ref_periods = [float(2 * np.pi / np.linalg.norm(item.k_loc)) for item in ref_carriers]
    frames: list[dict] = []
    for path in evaluation_paths:
        image = load_gray(path)
        if image.shape != reference.shape:
            frames.append({"frame": path.name, "status": "fail", "reason": "shape_mismatch"})
            continue
        carriers = calculate_carriers(
            flatfield_normalize(image) - flatfield_normalize(image).mean()
        )
        periods = [float(2 * np.pi / np.linalg.norm(item.k_loc)) for item in carriers]
        mismatch = max(abs(a - b) / max(a, 1e-12) for a, b in zip(ref_periods, periods))
        frames.append({"frame": path.name, "carrier_period_relative_error": mismatch})
    if not evaluation_paths:
        status = "unverified"
    elif any(item.get("status") == "fail" for item in frames):
        status = "fail"
    elif any(item["carrier_period_relative_error"] > 0.01 for item in frames):
        status = "warn"
    else:
        status = "pass"
    report = {
        "candidate_id": candidate["id"],
        "status": status,
        "reason": "no_static_evaluation_frames" if not evaluation_paths else "carrier_check_only",
        "reference_periods_px": ref_periods,
        "frames": frames,
    }
    report_path = _candidate_dir(project_dir, candidate["id"]) / "compatibility.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    candidate["compatibility"] = {
        "status": status,
        "report": report_path.relative_to(project_dir).as_posix(),
    }
    return report
