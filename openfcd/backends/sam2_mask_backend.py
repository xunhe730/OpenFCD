"""SAM2 subprocess backend for automatic masking.

Reads a JSON manifest (``--input``) and writes one mask record per frame
(``--output``). torch and SAM2 are optional and imported only inside the
functions that need them.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from skimage.draw import polygon as draw_polygon
from skimage.io import imread, imsave

from openfcd import __version__
from openfcd.core.auto_mask_tracking import (
    decode_mask_rle,
    encode_mask_rle,
    mask_to_body_polygon,
    mask_to_box_polygon,
)

OBJ_ID = 1


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a temporary file, so readers never see a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _import_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "openfcd": __version__}
    try:
        import torch

        versions["torch"] = getattr(torch, "__version__", "unknown")
        versions["cuda_available"] = str(torch.cuda.is_available())
        versions["cuda"] = str(getattr(torch.version, "cuda", ""))
    except Exception as exc:  # pragma: no cover - depends on external env
        versions["torch_error"] = str(exc)
    try:
        import sam2

        versions["sam2"] = getattr(sam2, "__version__", "unknown")
    except Exception as exc:  # pragma: no cover - depends on external env
        versions["sam2_error"] = str(exc)
    return versions


def _frame_shape(path: Path) -> tuple[int, int]:
    img = imread(str(path))
    return int(img.shape[0]), int(img.shape[1])


def _polygon_mask(shape: tuple[int, int], vertices: list[list[float]]) -> np.ndarray:
    rr, cc = draw_polygon([v[0] for v in vertices], [v[1] for v in vertices], shape=shape)
    mask = np.zeros(shape, dtype=bool)
    mask[rr, cc] = True
    return mask


def _prepare_video_dir(
    frames: list[dict[str, Any]],
    work_dir: Path,
    progress_cb: Callable[[int, str], None] | None = None,
) -> tuple[Path, list[str]]:
    """Write the frames as numbered JPEGs, the input format of SAM2."""
    video_dir = work_dir / "sam2_video_frames"
    video_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for idx, rec in enumerate(frames):
        src = Path(rec["path"])
        dst = video_dir / f"{idx:06d}.jpg"
        names.append(rec["name"])
        if src.suffix.lower() in {".jpg", ".jpeg"}:
            shutil.copyfile(src, dst)
        else:
            img = imread(str(src))
            imsave(str(dst), img, check_contrast=False)
        if progress_cb is not None:
            progress_cb(idx + 1, rec["name"])
    return video_dir, names


def _chunk_video_dir(video_dir: Path, work_dir: Path, start: int, stop: int) -> Path:
    """Hard-link frames ``[start, stop)`` into a directory numbered from zero.

    SAM2 loads a whole directory into its inference state, so memory grows with
    sequence length; a short window keeps it bounded.
    """
    chunk_dir = work_dir / "sam2_video_chunks" / f"{start:06d}_{stop - 1:06d}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for local_idx, global_idx in enumerate(range(start, stop)):
        src = video_dir / f"{global_idx:06d}.jpg"
        dst = chunk_dir / f"{local_idx:06d}.jpg"
        try:
            os.link(src, dst)
        except OSError:
            # Some filesystems do not allow hard links.
            shutil.copyfile(src, dst)
    return chunk_dir


def _build_predictor(options: dict[str, Any]):
    import torch

    device = options.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    hf_model_id = options.get("hf_model_id") or options.get("model_id")
    if hf_model_id:
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        predictor = SAM2VideoPredictor.from_pretrained(hf_model_id, device=device)
        return predictor, device

    checkpoint = options.get("checkpoint") or options.get("checkpoint_path")
    model_cfg = options.get("model_cfg") or "configs/sam2.1/sam2.1_hiera_l.yaml"
    if not checkpoint:
        raise RuntimeError(
            "SAM2 backend requires options.checkpoint/checkpoint_path or options.hf_model_id"
        )
    from sam2.build_sam import build_sam2_video_predictor

    predictor = build_sam2_video_predictor(
        model_cfg,
        checkpoint,
        device=device,
        vos_optimized=bool(options.get("vos_optimized", False)),
    )
    return predictor, device


def _mask_and_confidence_from_logits(mask_logits: Any) -> tuple[np.ndarray, float]:
    """Return the (H, W) binary mask and a confidence in [0, 1]."""
    try:
        import torch

        tensor_type = torch.Tensor
    except ImportError:
        tensor_type = ()

    if isinstance(mask_logits, tensor_type):
        logits = mask_logits.detach().float().cpu().numpy()
    else:
        logits = np.asarray(mask_logits, dtype=np.float32)
    logits = np.squeeze(logits)
    if logits.ndim != 2:
        raise ValueError(f"expected 2D mask logits after squeeze, got shape {logits.shape}")
    mask = logits > 0
    if not mask.any():
        return mask.astype(bool), 0.0
    # Margin: distance of foreground logits from the decision boundary.
    # Stability: IoU of the masks at stricter and looser thresholds, as in SAM.
    margin = float(np.mean(np.tanh(np.abs(logits[mask]))))
    loose = logits > -0.5
    strict = logits > 0.5
    union = int(loose.sum())
    stability = float(strict.sum() / union) if union else 0.0
    confidence = float(np.clip(0.5 * margin + 0.5 * stability, 0.0, 1.0))
    return mask.astype(bool), confidence


def _init_predictor_state(predictor: Any, video_dir: Path, options: dict[str, Any]) -> Any:
    """Initialize the SAM2 video state; CPU offloading is off unless requested."""
    return predictor.init_state(
        str(video_dir),
        offload_video_to_cpu=bool(options.get("offload_video_to_cpu", False)),
        offload_state_to_cpu=bool(options.get("offload_state_to_cpu", False)),
        async_loading_frames=bool(options.get("async_loading_frames", False)),
    )


def _release_predictor_state(predictor: Any, state: Any, device: str) -> None:
    """Free the memory of a finished window before the next one is loaded."""
    try:
        predictor.reset_state(state)
    except Exception:
        # Not all SAM2 predictor variants support reset_state; the next
        # init_state call does not depend on it.
        pass
    del state
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def _run_sam2_chunked(
    manifest: dict[str, Any],
    *,
    work_dir: Path,
    video_dir: Path,
    frame_names: list[str],
    anchors: dict[str, Any],
    options: dict[str, Any],
    fit: dict[str, Any],
    progress_path: Path,
    partial_path: Path,
    started: float,
    chunk_frames: int,
) -> dict[str, Any]:
    """Run SAM2 over temporal windows, carrying boundary masks forward.

    Each window has its own video state, seeded with the previous window's
    boundary mask or a manual anchor. Frames before the first anchor are tracked
    in reverse the same way. Manual anchors always override predictions.
    """
    import torch

    frames = list(manifest["frames"])
    frame_index = {rec["name"]: i for i, rec in enumerate(frames)}
    fit_mode = str(fit.get("mode") or "edge")
    box_method = str(fit.get("box_method") or "min_area_rect")
    edge_tolerance = float(
        fit.get("edge_simplify_tolerance", options.get("simplify_tolerance", 2.0))
    )
    edge_max_vertices = int(fit.get("edge_max_vertices", 128))
    progress_every = max(1, int(options.get("progress_every_frames", 25)))
    manual_masks = {
        frame_index[name]: _polygon_mask(
            _frame_shape(Path(frames[frame_index[name]]["path"])),
            payload["vertices"],
        )
        for name, payload in anchors.items()
    }
    first_anchor_idx = min(manual_masks)
    predictor, device = _build_predictor(options)
    use_amp = device == "cuda"
    forward_completed = 0
    reverse_completed = 0
    fitted_completed = 0
    masks_rle: dict[int, dict[str, Any]] = {}

    def publish(
        stage: str, direction: str, frame_idx: int | None, *, window: tuple[int, int] | None = None
    ) -> None:
        _write_json_atomic(
            progress_path,
            {
                "schema_version": 1,
                "status": "running",
                "stage": stage,
                "direction": direction,
                "frame_index": frame_idx,
                "frame_name": frame_names[frame_idx] if frame_idx is not None else None,
                "total_frames": len(frames),
                "forward_completed": forward_completed,
                "reverse_completed": reverse_completed,
                "fitted_completed": fitted_completed,
                "unique_masks": len(masks_rle),
                "chunk_frames": chunk_frames,
                "window": list(window) if window is not None else None,
                "elapsed_s": round(time.monotonic() - started, 3),
                "progress_every_frames": progress_every,
                "partial_masks": str(partial_path),
                "resumable": False,
                "note": "Masks are durable by window; SAM2 video state is intentionally discarded between windows.",
            },
        )

    def record(
        index: int,
        mask: np.ndarray,
        *,
        direction: str,
        source: str,
        confidence: float,
    ) -> None:
        if index in manual_masks:
            mask = manual_masks[index]
            source = "anchor"
            confidence = 1.0
        masks_rle[index] = {
            "mask_rle": encode_mask_rle(mask),
            "source": source,
            "confidence": float(confidence),
        }

    def propagate_window(
        start: int,
        stop: int,
        *,
        direction: str,
        seed_index: int,
        seed_mask: np.ndarray,
    ) -> tuple[dict[int, np.ndarray], dict[int, float]]:
        local_dir = _chunk_video_dir(video_dir, work_dir, start, stop)
        state = _init_predictor_state(predictor, local_dir, options)
        window_masks: dict[int, np.ndarray] = {}
        window_confidence: dict[int, float] = {}
        prompts = {idx: mask for idx, mask in manual_masks.items() if start <= idx < stop}
        prompts.setdefault(seed_index, seed_mask)
        try:
            for global_idx, mask in sorted(prompts.items()):
                predictor.add_new_mask(
                    state, frame_idx=global_idx - start, obj_id=OBJ_ID, mask=mask
                )
                window_masks[global_idx] = mask
                window_confidence[global_idx] = 1.0 if global_idx in manual_masks else 0.5
            with (
                torch.inference_mode(),
                torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext(),
            ):
                kwargs: dict[str, Any] = {}
                if direction == "reverse":
                    kwargs.update(start_frame_idx=seed_index - start, reverse=True)
                for out_idx, obj_ids, mask_logits in predictor.propagate_in_video(state, **kwargs):
                    obj_ids = list(obj_ids)
                    if OBJ_ID in obj_ids:
                        global_idx = start + int(out_idx)
                        mask, confidence = _mask_and_confidence_from_logits(
                            mask_logits[obj_ids.index(OBJ_ID)]
                        )
                        window_masks[global_idx] = mask
                        window_confidence[global_idx] = confidence
            for global_idx, mask in prompts.items():
                window_masks[global_idx] = mask
                if global_idx in manual_masks:
                    window_confidence[global_idx] = 1.0
            return window_masks, window_confidence
        finally:
            _release_predictor_state(predictor, state, device)

    with partial_path.open("w", encoding="utf-8") as partial_handle:
        cursor = first_anchor_idx
        seed = manual_masks[first_anchor_idx]
        while cursor < len(frames):
            # Later windows start on the last frame of the previous one, so its
            # mask can seed them. Seeding the first new frame instead would
            # overwrite that frame with the previous mask.
            window_start = cursor if cursor == first_anchor_idx else cursor - 1
            stop = min(len(frames), window_start + chunk_frames)
            window, window_confidence = propagate_window(
                window_start,
                stop,
                direction="forward",
                seed_index=window_start,
                seed_mask=seed,
            )
            if any(idx not in window for idx in range(cursor, stop)):
                raise RuntimeError(
                    f"SAM2 forward window {window_start}:{stop} returned incomplete masks"
                )
            for idx in range(cursor, stop):
                record(
                    idx,
                    window[idx],
                    direction="forward",
                    source="propagated",
                    confidence=window_confidence.get(idx, 0.0),
                )
                partial_handle.write(
                    json.dumps(
                        {
                            "frame_index": idx,
                            "frame": frame_names[idx],
                            "mask_rle": masks_rle[idx]["mask_rle"],
                            "direction": "forward",
                            "source": masks_rle[idx]["source"],
                        }
                    )
                    + "\n"
                )
            partial_handle.flush()
            forward_completed += stop - cursor
            publish("propagating", "forward", stop - 1, window=(window_start, stop - 1))
            seed = window[stop - 1]
            cursor = stop

        cursor = first_anchor_idx
        seed = manual_masks[first_anchor_idx]
        while cursor > 0:
            start = max(0, cursor - chunk_frames + 1)
            stop = cursor + 1
            window, window_confidence = propagate_window(
                start, stop, direction="reverse", seed_index=cursor, seed_mask=seed
            )
            if any(idx not in window for idx in range(start, stop)):
                raise RuntimeError(f"SAM2 reverse window {start}:{stop} returned incomplete masks")
            for idx in range(start, cursor):
                record(
                    idx,
                    window[idx],
                    direction="reverse",
                    source="propagated",
                    confidence=window_confidence.get(idx, 0.0),
                )
                partial_handle.write(
                    json.dumps(
                        {
                            "frame_index": idx,
                            "frame": frame_names[idx],
                            "mask_rle": masks_rle[idx]["mask_rle"],
                            "direction": "reverse",
                            "source": masks_rle[idx]["source"],
                        }
                    )
                    + "\n"
                )
            partial_handle.flush()
            reverse_completed += cursor - start
            publish("propagating", "reverse", start, window=(start, stop - 1))
            seed = window[start]
            cursor = start

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for idx, name in enumerate(frame_names):
        saved = masks_rle.get(idx)
        if saved is None:
            failures.append(name)
            records.append({"frame": name, "failure": "missing_mask"})
            continue
        mask = decode_mask_rle(saved["mask_rle"])
        poly = (
            mask_to_box_polygon(mask, method=box_method)
            if fit_mode == "box"
            else mask_to_body_polygon(
                mask,
                tolerance=edge_tolerance,
                max_vertices=edge_max_vertices,
            )
        )
        if poly is None:
            failures.append(name)
            records.append({"frame": name, "failure": "empty_or_degenerate_mask"})
            continue
        raw_vertex_count: int | None = None
        if fit_mode != "box":
            raw_poly = mask_to_body_polygon(mask, tolerance=0.0, max_vertices=1000000)
            raw_vertex_count = int(raw_poly.vertex_count) if raw_poly is not None else 0
        records.append(
            {
                "frame": name,
                "vertices": poly.vertices,
                "mask_rle": saved["mask_rle"],
                "confidence": float(saved.get("confidence", 0.0)),
                "source": saved["source"],
                "fit_mode_requested": fit_mode,
                "fit_mode_applied": fit_mode,
                "canonical_vertex_count": poly.vertex_count,
                "raw_vertex_count": raw_vertex_count,
                "mask_area": int(mask.sum()),
            }
        )
        fitted_completed += 1
        if fitted_completed % progress_every == 0 or fitted_completed == len(frame_names):
            publish("fitting_boxes" if fit_mode == "box" else "fitting_edges", "none", idx)

    _write_json_atomic(
        progress_path,
        {
            "schema_version": 1,
            "status": "complete",
            "stage": "complete",
            "direction": "none",
            "total_frames": len(frames),
            "forward_completed": forward_completed,
            "reverse_completed": reverse_completed,
            "fitted_completed": fitted_completed,
            "unique_masks": len(masks_rle),
            "chunk_frames": chunk_frames,
            "elapsed_s": round(time.monotonic() - started, 3),
            "partial_masks": str(partial_path),
            "resumable": False,
        },
    )
    return {
        "backend": "sam2",
        "created": datetime.now(UTC).isoformat(),
        "frames": records,
        "failure_frames": failures,
        "backend_meta": {
            "versions": _import_versions(),
            "options": options,
            "fit": fit,
            "device": device,
            "temporal_chunk_frames": chunk_frames,
        },
    }


def _run_sam2(manifest: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import torch

    frames = list(manifest["frames"])
    anchors: dict[str, Any] = dict(manifest["anchors"])
    options = dict(manifest.get("backend_options") or {})
    if not options.get("checkpoint") and not options.get("checkpoint_path"):
        env_checkpoint = os.environ.get("OPENFCD_SAM2_CHECKPOINT")
        if env_checkpoint:
            options["checkpoint"] = env_checkpoint
    if not options.get("device"):
        env_device = os.environ.get("OPENFCD_SAM2_DEVICE")
        if env_device:
            options["device"] = env_device
    if not options.get("chunk_frames"):
        env_chunk_frames = os.environ.get("OPENFCD_SAM2_CHUNK_FRAMES")
        if env_chunk_frames:
            options["chunk_frames"] = int(env_chunk_frames)
    fit = dict(manifest.get("fit") or {})
    fit_mode = str(fit.get("mode") or "edge")
    box_method = str(fit.get("box_method") or "min_area_rect")
    edge_tolerance = float(
        fit.get("edge_simplify_tolerance", options.get("simplify_tolerance", 2.0))
    )
    edge_max_vertices = int(fit.get("edge_max_vertices", 128))
    if manifest.get("checkpoint") and not options.get("checkpoint"):
        options["checkpoint"] = manifest["checkpoint"]

    # Progress and partial masks go to the persistent work directory, not the
    # temporary one, so that they survive a crash or cancellation.
    status_dir = Path(manifest.get("work_dir") or work_dir)
    progress_path = status_dir / "progress.json"
    partial_path = status_dir / "partial_masks.jsonl"
    progress_every = max(1, int(options.get("progress_every_frames", 25)))
    started = time.monotonic()
    forward_completed = 0
    reverse_completed = 0
    fitted_completed = 0
    masks_by_idx: dict[int, np.ndarray] = {}
    confidence_by_idx: dict[int, float] = {}
    manual_masks_by_idx: dict[int, np.ndarray] = {}

    def publish(stage: str, direction: str, frame_idx: int | None = None) -> None:
        _write_json_atomic(
            progress_path,
            {
                "schema_version": 1,
                "status": "running",
                "stage": stage,
                "direction": direction,
                "frame_index": frame_idx,
                "frame_name": frame_names[frame_idx] if frame_idx is not None else None,
                "total_frames": len(frames),
                "forward_completed": forward_completed,
                "reverse_completed": reverse_completed,
                "fitted_completed": fitted_completed,
                "unique_masks": len(masks_by_idx),
                "elapsed_s": round(time.monotonic() - started, 3),
                "progress_every_frames": progress_every,
                "partial_masks": str(partial_path),
                "resumable": False,
                "note": "Partial masks are durable for inspection/refit; SAM2 video state itself is not resumable.",
            },
        )

    def write_partial(handle: TextIO, idx: int, mask: np.ndarray, direction: str) -> None:
        record = {
            "frame_index": idx,
            "frame": frame_names[idx],
            "mask_rle": encode_mask_rle(mask),
            "direction": direction,
        }
        handle.write(json.dumps(record) + "\n")
        handle.flush()

    def preparing_video(done: int, name: str) -> None:
        if done % progress_every != 0 and done != len(frames):
            return
        _write_json_atomic(
            progress_path,
            {
                "schema_version": 1,
                "status": "running",
                "stage": "preparing_video",
                "direction": "none",
                "prepared_frames": done,
                "total_frames": len(frames),
                "frame_name": name,
                "elapsed_s": round(time.monotonic() - started, 3),
                "progress_every_frames": progress_every,
                "partial_masks": str(partial_path),
                "resumable": False,
            },
        )

    video_dir, frame_names = _prepare_video_dir(frames, work_dir, preparing_video)
    publish("video_prepared", "none")
    frame_index = {rec["name"]: i for i, rec in enumerate(frames)}
    chunk_frames = max(0, int(options.get("chunk_frames", 0)))
    if chunk_frames:
        if chunk_frames < 2:
            raise ValueError("SAM2 chunk_frames must be at least 2 when enabled")
        return _run_sam2_chunked(
            manifest,
            work_dir=work_dir,
            video_dir=video_dir,
            frame_names=frame_names,
            anchors=anchors,
            options=options,
            fit=fit,
            progress_path=progress_path,
            partial_path=partial_path,
            started=started,
            chunk_frames=chunk_frames,
        )
    predictor, device = _build_predictor(options)
    state = _init_predictor_state(predictor, video_dir, options)

    for anchor_name in sorted(anchors, key=lambda n: frame_index[n]):
        vertices = anchors[anchor_name]["vertices"]
        shape = _frame_shape(Path(frames[frame_index[anchor_name]]["path"]))
        mask = _polygon_mask(shape, vertices)
        predictor.add_new_mask(state, frame_idx=frame_index[anchor_name], obj_id=OBJ_ID, mask=mask)
        # SAM2 can omit conditioning frames from propagate_in_video output; keep
        # the anchor so that it is not counted as missing.
        anchor_idx = frame_index[anchor_name]
        masks_by_idx[anchor_idx] = mask
        manual_masks_by_idx[anchor_idx] = mask
        confidence_by_idx[anchor_idx] = 1.0

    use_amp = device == "cuda"
    amp_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
    with (
        partial_path.open("w", encoding="utf-8") as partial_handle,
        torch.inference_mode(),
        amp_ctx,
    ):
        for out_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
            obj_ids = list(obj_ids)
            if OBJ_ID not in obj_ids:
                continue
            obj_pos = obj_ids.index(OBJ_ID)
            idx = int(out_idx)
            mask, confidence = _mask_and_confidence_from_logits(mask_logits[obj_pos])
            if idx in manual_masks_by_idx:
                mask = manual_masks_by_idx[idx]
                confidence = 1.0
            masks_by_idx[idx] = mask
            confidence_by_idx[idx] = confidence
            forward_completed += 1
            write_partial(partial_handle, idx, mask, "forward")
            if forward_completed % progress_every == 0 or forward_completed == len(frames):
                publish("propagating", "forward", idx)
        # Forward propagation starts at the earliest anchor, so only the frames
        # before it need a reverse pass. Starting from a later anchor would
        # recompute frames already covered.
        first_anchor_idx = min(frame_index[name] for name in anchors)
        if first_anchor_idx > 0:
            for out_idx, obj_ids, mask_logits in predictor.propagate_in_video(
                state, start_frame_idx=first_anchor_idx, reverse=True
            ):
                obj_ids = list(obj_ids)
                if OBJ_ID not in obj_ids:
                    continue
                obj_pos = obj_ids.index(OBJ_ID)
                idx = int(out_idx)
                mask, confidence = _mask_and_confidence_from_logits(mask_logits[obj_pos])
                if idx in manual_masks_by_idx:
                    mask = manual_masks_by_idx[idx]
                    confidence = 1.0
                if idx not in confidence_by_idx:
                    masks_by_idx[idx] = mask
                    confidence_by_idx[idx] = confidence
                    write_partial(partial_handle, idx, mask, "reverse")
                reverse_completed += 1
                if reverse_completed % progress_every == 0 or idx == 0:
                    publish("propagating", "reverse", idx)

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for idx, name in enumerate(frame_names):
        mask = masks_by_idx.get(idx)
        if mask is None:
            failures.append(name)
            records.append({"frame": name, "failure": "missing_mask"})
            continue
        if fit_mode == "box":
            poly = mask_to_box_polygon(mask, method=box_method)
        else:
            poly = mask_to_body_polygon(
                mask,
                tolerance=edge_tolerance,
                max_vertices=edge_max_vertices,
            )
        if poly is None:
            failures.append(name)
            records.append({"frame": name, "failure": "empty_or_degenerate_mask"})
            continue
        # The raw contour is costly and only describes the simplification of
        # edge fits, so box mode skips it.
        raw_vertex_count: int | None = None
        if fit_mode != "box":
            raw_poly = mask_to_body_polygon(mask, tolerance=0.0, max_vertices=1000000)
            raw_vertex_count = int(raw_poly.vertex_count) if raw_poly is not None else 0
        records.append(
            {
                "frame": name,
                "vertices": poly.vertices,
                "mask_rle": encode_mask_rle(mask),
                "confidence": float(confidence_by_idx.get(idx, 0.0)),
                "source": "anchor" if name in anchors else "propagated",
                "fit_mode_requested": fit_mode,
                "fit_mode_applied": fit_mode,
                "canonical_vertex_count": poly.vertex_count,
                "raw_vertex_count": raw_vertex_count,
                "mask_area": int(mask.sum()),
            }
        )
        fitted_completed += 1
        if fitted_completed % progress_every == 0 or fitted_completed == len(frame_names):
            publish("fitting_boxes" if fit_mode == "box" else "fitting_edges", "none", idx)

    _write_json_atomic(
        progress_path,
        {
            "schema_version": 1,
            "status": "complete",
            "stage": "complete",
            "direction": "none",
            "total_frames": len(frames),
            "forward_completed": forward_completed,
            "reverse_completed": reverse_completed,
            "fitted_completed": fitted_completed,
            "unique_masks": len(masks_by_idx),
            "elapsed_s": round(time.monotonic() - started, 3),
            "partial_masks": str(partial_path),
            "resumable": False,
        },
    )

    return {
        "backend": "sam2",
        "created": datetime.now(UTC).isoformat(),
        "frames": records,
        "failure_frames": failures,
        "backend_meta": {
            "versions": _import_versions(),
            "options": options,
            "fit": fit,
            "device": device,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenFCD SAM2 auto-mask backend")
    parser.add_argument("--input", required=True, help="OpenFCD backend manifest JSON")
    parser.add_argument("--output", required=True, help="Backend output JSON")
    args = parser.parse_args(argv)

    manifest_path = Path(args.input)
    output_path = Path(args.output)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    work_base = Path(manifest.get("work_dir") or output_path.parent)
    work_base.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    keep_work = bool((manifest.get("backend_options") or {}).get("keep_work_dir", False))
    try:
        if keep_work:
            work_dir = work_base / "sam2_work"
            if work_dir.exists():
                shutil.rmtree(work_dir)
            work_dir.mkdir()
            result = _run_sam2(manifest, work_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="openfcd-sam2-", dir=str(work_base)) as td:
                result = _run_sam2(manifest, Path(td))
        output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        error = {
            "backend": "sam2",
            "created": datetime.now(UTC).isoformat(),
            "error": str(exc),
            "backend_meta": {"versions": _import_versions()},
            "frames": [],
            "failure_frames": [rec.get("name", "") for rec in manifest.get("frames", [])],
        }
        output_path.write_text(json.dumps(error, indent=2), encoding="utf-8")
        print(f"OpenFCD SAM2 backend failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover - run as a subprocess
    raise SystemExit(main())
