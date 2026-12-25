"""Compute stage: run ``compute_frame`` on every frame and store the results."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from openfcd.io.project import ProjectModel
from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.base import CancelledError, CancelToken, StageEvent

# Failures that mark one frame, or its QC verdict, as bad without aborting the run.
_COMPUTE_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    ArithmeticError,
    IndexError,
    OSError,
    MemoryError,
    TypeError,
    AttributeError,
)
_QC_ERRORS: tuple[type[BaseException], ...] = (
    KeyError,
    ValueError,
    AttributeError,
    ImportError,
    RuntimeError,
    TypeError,
)


class ComputeStage:
    """Process each frame through the FCD pipeline via ``compute_frame``."""

    name: str = "compute"

    def run(self, ctx: dict, cancel: CancelToken | None = None) -> Iterator[StageEvent]:
        from openfcd.pipeline.aggregate import EtaAccumulator
        from openfcd.pipeline.frame import (
            FrameInputsSnapshot,
            build_frame_inputs,
            compute_frame,
            prepare_reference_precompute,
        )

        run_id: str = ctx.get("run_id", "")
        frame_paths: list[Path] = ctx.get("frame_paths", [])
        frame_count: int = ctx.get("frame_count", 0)
        result_store: HDF5ResultStore | None = ctx.get("result_store")
        project: ProjectModel = ctx["project"]

        disabled = set(ctx.get("disabled_frame_indices", []))
        frame_items = list(
            zip(ctx.get("frame_ids", range(len(frame_paths))), frame_paths, strict=True)
        )
        if disabled:
            frame_items = [(i, fp) for i, fp in frame_items if i not in disabled]
            ctx["frame_paths"] = [fp for _, fp in frame_items]
            frame_count = len(frame_items)
            ctx["frame_count"] = frame_count
        yield StageEvent(
            kind="start",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=0.0,
            total=frame_count,
            completed=0,
            metrics={"action": "starting_compute"},
            run_id=run_id,
        )
        if cancel and cancel.is_cancelled:
            yield StageEvent(
                kind="cancel",
                stage=self.name,
                batch=None,
                frame_idx=None,
                substage=None,
                progress=None,
                total=None,
                completed=None,
                metrics={},
                run_id=run_id,
            )
            return

        t0 = time.time()
        snapshot = prepare_reference_precompute(
            FrameInputsSnapshot.from_run_context(ctx), fast_preview=False
        )
        ctx["mask_run_id"] = snapshot.mask_run_id
        ctx["reference_precompute"] = snapshot.reference_precompute is not None
        accumulator = EtaAccumulator()
        ctx["eta_accumulator"] = accumulator
        ctx["frame_calibrations"] = []
        _configure_qc_map_sampling(ctx, frame_items)

        from openfcd.runtime import resolve_worker_selection

        worker_selection = resolve_worker_selection(
            ctx.get("workers", -1),
            frame_count,
            project_dir=ctx.get("project_dir"),
            project=project,
            annotation=ctx.get("annotation"),
            reference=snapshot.ref_img,
        )
        effective_workers = worker_selection.workers
        ctx["effective_workers"] = effective_workers
        ctx["worker_selection"] = worker_selection.mode
        ctx["worker_profile_path"] = worker_selection.profile_path
        ctx["execution_backend"] = "cpu_thread_pool" if effective_workers > 1 else "cpu_serial"
        _write_compute_progress(
            ctx,
            frame_count=frame_count,
            processed=0,
            errors=0,
            started_at=t0,
            status="running",
        )

        if effective_workers > 1:
            yield from self._run_parallel(
                ctx=ctx,
                cancel=cancel,
                snapshot=snapshot,
                frame_items=frame_items,
                frame_count=frame_count,
                result_store=result_store,
                project=project,
                accumulator=accumulator,
                workers=effective_workers,
                started_at=t0,
            )
            return

        processed = 0
        errors = 0

        for ordinal, (frame_idx, frame_path) in enumerate(frame_items):
            if cancel and cancel.is_cancelled:
                break
            yield StageEvent(
                kind="progress",
                stage=self.name,
                batch="default",
                frame_idx=frame_idx,
                substage="loading",
                progress=ordinal / max(frame_count, 1),
                total=frame_count,
                completed=processed,
                metrics={"frame": frame_path.name, "frame_no": f"{ordinal + 1}/{frame_count}"},
                run_id=run_id,
            )
            sub_events: list[tuple[float, str]] = []

            def _cb(pct: int, lbl: str, _i=ordinal) -> None:
                sub_events.append((_i + pct / 100.0, lbl))

            result = None
            err: str | None = None
            try:
                inputs = build_frame_inputs(snapshot, frame_path, fast_preview=False)
                if inputs.def_img.shape != snapshot.ref_shape:
                    err = "shape_mismatch"
                else:
                    result = compute_frame(inputs, progress_cb=_cb, cancel=cancel)
            except CancelledError:
                raise
            except _COMPUTE_ERRORS as exc:
                # Record the failed frame and continue with the next one.
                err = str(exc)

            for local_prog, label in sub_events:
                yield StageEvent(
                    kind="progress",
                    stage=self.name,
                    batch="default",
                    frame_idx=frame_idx,
                    substage=label,
                    progress=local_prog / max(frame_count, 1),
                    total=frame_count,
                    completed=processed,
                    metrics={"frame": frame_path.name, "frame_no": f"{ordinal + 1}/{frame_count}"},
                    run_id=run_id,
                )

            if result is not None:
                _write_frame_result(result_store, project, frame_idx, frame_path, result, ctx)
                accumulator.update(result.eta_mm)
                processed += 1
            else:
                errors += 1
                _write_frame_error(result_store, frame_idx, frame_path, err or "")
            yield _frame_progress_event(
                self.name, run_id, frame_idx, frame_path.name, processed, errors, frame_count, t0
            )
            _write_compute_progress(
                ctx,
                frame_count=frame_count,
                processed=processed,
                errors=errors,
                started_at=t0,
                status="running",
                frame_idx=frame_idx,
                frame_name=frame_path.name,
            )

        ctx["batches_processed"] = ["default"]
        ctx["compute_errors"] = errors
        if cancel is not None:
            cancel.check()
        _write_compute_progress(
            ctx,
            frame_count=frame_count,
            processed=processed,
            errors=errors,
            started_at=t0,
            status="complete",
        )

        yield StageEvent(
            kind="finish",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=1.0,
            total=frame_count,
            completed=processed,
            metrics={"frames_processed": processed, "errors": errors},
            run_id=run_id,
        )

    def _run_parallel(
        self,
        *,
        ctx: dict,
        cancel: CancelToken | None,
        snapshot,
        frame_items: list[tuple[int, Path]],
        frame_count: int,
        result_store: HDF5ResultStore | None,
        project: ProjectModel,
        accumulator,
        workers: int,
        started_at: float,
    ) -> Iterator[StageEvent]:
        """Compute frames concurrently while preserving serial output order.

        SciPy and NumPy release the GIL in the expensive kernels, so threads
        share the reference arrays without pickling or copying them. Only the
        calling thread writes HDF5, in frame order, which keeps the file layout
        and the summation order of the mean and RMS.
        """
        from openfcd.pipeline.frame import build_frame_inputs, compute_frame

        run_id: str = ctx.get("run_id", "")
        processed = 0
        errors = 0
        t0 = started_at

        def compute_one(frame_path: Path):
            try:
                inputs = build_frame_inputs(snapshot, frame_path, fast_preview=False)
                if inputs.def_img.shape != snapshot.ref_shape:
                    return None, "shape_mismatch"
                return compute_frame(inputs, cancel=cancel), None
            except CancelledError:
                raise
            except _COMPUTE_ERRORS as exc:
                return None, str(exc)

        pending: dict[Future, tuple[int, int, Path]] = {}
        ready: dict[int, tuple[int, Path, object | None, str | None]] = {}
        next_submit = 0
        next_write = 0

        def submit_available(executor: ThreadPoolExecutor) -> None:
            nonlocal next_submit
            while (
                next_submit < frame_count
                and len(pending) < workers
                and not (cancel and cancel.is_cancelled)
            ):
                frame_idx, frame_path = frame_items[next_submit]
                future = executor.submit(compute_one, frame_path)
                pending[future] = (next_submit, frame_idx, frame_path)
                next_submit += 1

        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="openfcd-frame"
        ) as executor:
            submit_available(executor)
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    ordinal, frame_idx, frame_path = pending.pop(future)
                    result, err = future.result()
                    ready[ordinal] = (frame_idx, frame_path, result, err)
                submit_available(executor)

                while next_write in ready:
                    frame_idx, frame_path, result, err = ready.pop(next_write)
                    if cancel and cancel.is_cancelled:
                        break
                    if result is not None:
                        _write_frame_result(
                            result_store, project, frame_idx, frame_path, result, ctx
                        )
                        accumulator.update(result.eta_mm)
                        processed += 1
                    else:
                        errors += 1
                        _write_frame_error(result_store, frame_idx, frame_path, err or "")
                    yield _frame_progress_event(
                        self.name,
                        run_id,
                        frame_idx,
                        frame_path.name,
                        processed,
                        errors,
                        frame_count,
                        t0,
                    )
                    _write_compute_progress(
                        ctx,
                        frame_count=frame_count,
                        processed=processed,
                        errors=errors,
                        started_at=t0,
                        status="running",
                        frame_idx=frame_idx,
                        frame_name=frame_path.name,
                    )
                    next_write += 1

                if cancel and cancel.is_cancelled:
                    for future in pending:
                        future.cancel()
                    break

        ctx["batches_processed"] = ["default"]
        ctx["compute_errors"] = errors
        if cancel is not None:
            cancel.check()
        _write_compute_progress(
            ctx,
            frame_count=frame_count,
            processed=processed,
            errors=errors,
            started_at=t0,
            status="complete",
        )
        yield StageEvent(
            kind="finish",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=1.0,
            total=frame_count,
            completed=processed,
            metrics={
                "frames_processed": processed,
                "errors": errors,
                "effective_workers": workers,
                "execution_backend": "cpu_thread_pool",
            },
            run_id=run_id,
        )

    def dry_run(self, ctx: dict) -> list[str]:
        return ["process_frames", "write_per_frame_hdf5"]


def _write_frame_result(
    result_store: HDF5ResultStore | None,
    project: ProjectModel,
    frame_idx: int,
    frame_path: Path,
    result,
    ctx: dict,
) -> None:
    if result_store is None:
        return
    attrs: dict = {"status": "ok", "frame_path": str(frame_path.name)}
    calibration = result.calibration
    if calibration:
        attrs.update(calibration)
        if "pattern_period_mm" in calibration and "checker_cell_mm" not in attrs:
            attrs["checker_cell_mm"] = float(calibration["pattern_period_mm"])
            attrs["checker_cell_semantics"] = (
                "single checker cell side length, not full black-white cycle"
            )
    attrs.update(result.qc_attrs or {})
    try:
        from openfcd.pipeline.qc import qc_verdict, thresholds_from_config

        verdict = qc_verdict(attrs, thresholds_from_config(getattr(project, "qc", None)))
        attrs["qc_verdict"] = verdict["verdict"]
        attrs["qc_reasons"] = "; ".join(verdict["reasons"])
    except _QC_ERRORS as exc:
        # A failed verdict must not abort the frame write.
        attrs["qc_verdict"] = "WARN"
        attrs["qc_reasons"] = f"qc verdict unavailable: {exc}"
    retain_qc_maps = ctx.get("qc_map_policy", "all") == "all" or frame_idx in ctx.get(
        "qc_map_frame_indices", set()
    )
    attrs["qc_maps_stored"] = bool(retain_qc_maps)
    result_store.write_frame(
        "default",
        frame_idx,
        result.eta_mm,
        attrs,
        qc_datasets=result.qc_datasets if retain_qc_maps else None,
    )
    if calibration:
        ctx["frame_calibrations"].append(dict(calibration))


def _write_frame_error(
    result_store: HDF5ResultStore | None, frame_idx: int, frame_path: Path, message: str
) -> None:
    """Record a failed frame; a single-pixel array stands in for its height field."""
    if result_store is not None:
        result_store.write_frame(
            "default",
            frame_idx,
            np.zeros((1, 1), dtype=np.float64),
            {"status": "error", "message": message, "frame_path": frame_path.name},
        )


def _configure_qc_map_sampling(ctx: dict, frame_items: list[tuple[int, Path]]) -> None:
    """Choose evenly spaced frame ids whose QC maps are stored under the sampled policy."""
    policy = ctx.get("qc_map_policy", "all")
    if policy != "sampled":
        ctx["qc_map_frame_indices"] = set()
        return
    requested = max(1, int(ctx.get("qc_map_samples", 24)))
    count = len(frame_items)
    if count <= requested:
        selected_ordinals = range(count)
    elif requested == 1:
        selected_ordinals = (0,)
    else:
        selected_ordinals = {round(i * (count - 1) / (requested - 1)) for i in range(requested)}
    ctx["qc_map_frame_indices"] = {frame_items[ordinal][0] for ordinal in selected_ordinals}


def _frame_progress_event(
    stage_name: str,
    run_id: str,
    frame_idx: int,
    frame_name: str,
    processed: int,
    errors: int,
    frame_count: int,
    t0: float,
) -> StageEvent:
    prog = (processed + errors) / max(frame_count, 1)
    done = processed + errors
    elapsed = time.time() - t0
    eta_sec = (elapsed / done) * (frame_count - done) if done > 0 else 0.0
    return StageEvent(
        kind="progress",
        stage=stage_name,
        batch="default",
        frame_idx=frame_idx,
        substage="processing_frame",
        progress=prog,
        total=frame_count,
        completed=processed,
        metrics={"frame": frame_name, "errors": errors, "eta_seconds": round(eta_sec, 1)},
        run_id=run_id,
    )


def _write_compute_progress(
    ctx: dict,
    *,
    frame_count: int,
    processed: int,
    errors: int,
    started_at: float,
    status: str,
    frame_idx: int | None = None,
    frame_name: str | None = None,
) -> None:
    """Atomically write ``progress.json`` to the run directory, if there is one.

    The file reports progress only; it is not a checkpoint to resume from.
    """
    run_dir = ctx.get("run_dir")
    if not run_dir:
        return
    completed = processed + errors
    elapsed = max(0.0, time.time() - started_at)
    eta_seconds = (elapsed / completed) * (frame_count - completed) if completed else None
    payload = {
        "schema_version": 1,
        "run_id": ctx.get("run_id", ""),
        "stage": "compute",
        "status": status,
        "frames_total": frame_count,
        "frames_completed": completed,
        "frames_processed": processed,
        "frames_errors": errors,
        "current_frame_index": frame_idx,
        "current_frame_name": frame_name,
        "requested_workers": ctx.get("workers", -1),
        "effective_workers": ctx.get("effective_workers", 1),
        "execution_backend": ctx.get("execution_backend", "cpu_serial"),
        "worker_selection": ctx.get("worker_selection", "heuristic"),
        "worker_profile_path": ctx.get("worker_profile_path"),
        "reference_precompute": bool(ctx.get("reference_precompute", False)),
        "elapsed_seconds": round(elapsed, 3),
        "eta_seconds": round(eta_seconds, 3) if eta_seconds is not None else None,
        "updated_at_epoch_s": time.time(),
    }
    path = Path(run_dir) / "progress.json"
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        # Progress reporting must not fail a run; the next frame retries.
        return
