"""Postprocess stage: write batch summaries and wave statistics, close the store."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from openfcd.io.fingerprint import compute_fingerprint
from openfcd.io.project import ProjectModel
from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.base import CancelToken, StageEvent
from openfcd.pipeline.summaries import _batch_calibration_meta

_WAVE_STATS_ERRORS: tuple[type[BaseException], ...] = (
    RuntimeError,
    ValueError,
    KeyError,
    OSError,
    IndexError,
    AttributeError,
    TypeError,
)


class PostprocessStage:
    """Compute batch summary statistics and finalize results.h5."""

    name: str = "postprocess"

    def run(self, ctx: dict, cancel: CancelToken | None = None) -> Iterator[StageEvent]:
        run_id: str = ctx.get("run_id", "")
        result_store: HDF5ResultStore | None = ctx.get("result_store")
        total_frames = ctx.get("frame_count", 0)
        project: ProjectModel = ctx["project"]
        fingerprint = compute_fingerprint(
            project,
            ctx.get("annotation"),
            ctx.get("project_dir"),
            mask_run_id=ctx.get("mask_run_id"),
        )
        ctx["config_fingerprint"] = fingerprint

        yield StageEvent(
            kind="start",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=0.0,
            total=None,
            completed=None,
            metrics={"action": "finalizing"},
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

        accumulator = ctx.get("eta_accumulator")
        if result_store is not None and accumulator is not None:
            if not accumulator.n_frames:
                raise RuntimeError(_no_result_message(result_store))
            yield StageEvent(
                kind="progress",
                stage=self.name,
                batch="default",
                frame_idx=None,
                substage="writing_summaries",
                progress=0.5,
                total=total_frames,
                completed=total_frames,
                metrics={"n_valid_frames": accumulator.n_frames},
                run_id=run_id,
            )

            eta_mean, eta_rms = accumulator.mean_and_rms()
            meta = {
                "n_frames": accumulator.n_frames,
                "n_errors": ctx.get("compute_errors", 0),
                "project_name": project.name,
                "config_fingerprint": fingerprint,
            }
            meta.update(_batch_calibration_meta(ctx.get("frame_calibrations", [])))
            result_store.write_batch(
                "default",
                data={
                    "eta_mean": eta_mean,
                    "eta_median": result_store.frame_median("default", eta_mean.shape),
                    "eta_rms": eta_rms,
                },
                meta=meta,
            )

        if result_store is not None:
            try:
                self._inject_wave_stats(result_store, ctx, run_id)
                yield StageEvent(
                    kind="progress",
                    stage=self.name,
                    batch=None,
                    frame_idx=None,
                    substage="wave_stats_done",
                    progress=0.98,
                    total=total_frames,
                    completed=total_frames,
                    metrics={"wave_stats": "ok"},
                    run_id=run_id,
                )
            except _WAVE_STATS_ERRORS as exc:
                # Report as a warning and finish the run, keeping eta and QC
                # data accessible.
                yield StageEvent(
                    kind="progress",
                    stage=self.name,
                    batch=None,
                    frame_idx=None,
                    substage="wave_stats_warning",
                    progress=0.98,
                    total=total_frames,
                    completed=total_frames,
                    metrics={"wave_stats_warning": str(exc), "level": "WARNING"},
                    run_id=run_id,
                )

        if result_store is not None:
            result_store.write_file_attrs({"annotation_fingerprint": fingerprint})
            result_store.close()
            ctx["result_store"] = None  # mark as closed

        yield StageEvent(
            kind="finish",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=1.0,
            total=total_frames,
            completed=total_frames,
            metrics={"batches": ctx.get("batches_processed", [])},
            run_id=run_id,
        )

    def _inject_wave_stats(
        self,
        store: HDF5ResultStore,
        ctx: dict,
        run_id: str = "",
    ) -> None:
        """Compute wave statistics and write them into the open result store.

        Do nothing without ``annotation.wave_stats`` and a profile line. Frames
        are read through the open handle, since the file is still being written.
        """
        from openfcd.pipeline.wave_stats_pipeline import compute_and_write_wave_stats

        annotation = ctx.get("annotation")
        if annotation is None:
            return
        if annotation.wave_stats is None or annotation.profile_line is None:
            return

        batches: list[str] = ctx.get("batches_processed", ["default"])
        px_per_mm_by_batch: dict[str, float] = {}
        for b in batches:
            try:
                meta = store.read_batch_meta(b)
                px_per_mm_by_batch[b] = float(meta.get("pixel_per_mm_median", 1.0))
            except Exception:  # noqa: BLE001 -- fall back to 1 px/mm
                px_per_mm_by_batch[b] = 1.0

        def eta_loader(batch: str, frame_id_str: str) -> np.ndarray:
            return store._file[f"batches/{batch}/frames/{frame_id_str}"][:]

        compute_and_write_wave_stats(
            annotation=annotation,
            store=store,
            batches=batches,
            px_per_mm_by_batch=px_per_mm_by_batch,
            eta_loader=eta_loader,
        )

    def dry_run(self, ctx: dict) -> list[str]:
        return ["compute_summaries", "wave_stats", "write_metadata", "close_store"]


def _no_result_message(result_store: HDF5ResultStore) -> str:
    """Explain why a run has no height field, quoting the error of its first frame."""
    frame_ids = result_store.list_frames("default")
    if not frame_ids:
        return "All selected frames are disabled in the project."
    reason = result_store.read_frame_attrs("default", frame_ids[0]).get("message")
    return f"No frame could be processed. First error: {reason}"
