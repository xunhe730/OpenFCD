"""Execution of the pipeline stages, and of complete runs in a project."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import suppress
from pathlib import Path

from openfcd.io.project import RunConfig
from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore, validate_run_id
from openfcd.pipeline.base import CancelledError, CancelToken, Stage, StageEvent
from openfcd.pipeline.summaries import build_run_manifest

# Files that the QC commands and the main window derive from results.h5 and
# store beside it.
_DERIVED_FILES = (
    "qc_summary.json",
    "frame_*_qc.png",
    "qc/frame_*_qc.png",
    "frame_*_sensitivity.json",
    "noise_floor_summary.json",
    "noise_floor_summary.h5",
)


class PipelineRunner:
    """Run stages in order over a shared context.

    Frames are parallelized inside the compute stage, which reads its worker
    count from the context.
    """

    def __init__(self, stages: list[Stage]):
        self._stages = stages

    def run(
        self,
        ctx: dict,
        cancel: CancelToken | None = None,
        progress: Callable[[StageEvent], None] | None = None,
    ) -> None:
        for event in self.iter(ctx, cancel):
            if progress is not None:
                progress(event)

    def iter(self, ctx: dict, cancel: CancelToken | None = None) -> Iterator[StageEvent]:
        for stage in self._stages:
            if cancel and cancel.is_cancelled:
                return
            yield from stage.run(ctx, cancel)

    def dry_run(self, ctx: dict) -> list[dict]:
        result: list[dict] = []
        for stage in self._stages:
            for action in stage.dry_run(ctx):
                result.append({"stage": stage.name, "action": action})
        return result


def execute_run(
    store: FileSessionStore,
    run_id: str,
    *,
    settings: RunConfig,
    workers: int,
    cancel: CancelToken,
    on_event: Callable[[StageEvent], None],
    frames_filter: str | None = None,
    frame_paths: Sequence[Path] | None = None,
    disabled_frame_indices: Collection[int] = (),
) -> None:
    """Run all stages on a project and record the result as ``runs/<run_id>``.

    ``frame_paths`` replaces the scan of the frame folder. A run that fails or
    is cancelled raises the error, or CancelledError, and leaves an earlier
    result of the same ID in place together with its manifest. A cancellation
    that arrives once the results are in place has no effect.
    """
    from openfcd.pipeline.stages import ComputeStage, PostprocessStage, PreprocessStage

    project = store.project
    run_dir = store._dir / "runs" / validate_run_id(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.h5"
    compression = None if settings.hdf5_compression == "none" else settings.hdf5_compression
    result_store = HDF5ResultStore.open(
        results_path,
        mode="w",
        compression=compression,
        compression_level=settings.hdf5_compression_level,
        storage_dtype=settings.hdf5_storage_dtype,
    )
    ctx: dict = {
        "project": project,
        "project_dir": store._dir,
        "frames_filter": frames_filter,
        "frame_paths_override": frame_paths,
        "disabled_frame_indices": disabled_frame_indices,
        "run_id": run_id,
        "run_dir": run_dir,
        "result_store": result_store,
        "annotation": store.annotation,
        "workers": workers,
        "result_storage_compression": settings.hdf5_compression,
        "result_storage_compression_level": settings.hdf5_compression_level if compression else 0,
        "result_storage_dtype": settings.hdf5_storage_dtype,
        "qc_map_policy": settings.qc_map_policy,
        "qc_map_samples": settings.qc_map_samples,
    }

    started = time.monotonic()

    def record(status: str) -> None:
        manifest = build_run_manifest(project, run_id, frames_filter, workers, status, ctx)
        manifest["duration_s"] = round(time.monotonic() - started, 1)
        store.record_run(run_id, manifest)

    try:
        result_store.write_file_attrs(
            {
                "qc_map_policy": settings.qc_map_policy,
                "qc_map_samples": settings.qc_map_samples,
                "result_storage_dtype": settings.hdf5_storage_dtype,
            }
        )
        runner = PipelineRunner([PreprocessStage(), ComputeStage(), PostprocessStage()])
        for event in runner.iter(ctx, cancel):
            on_event(event)
        if ctx["result_store"] is not None:
            raise CancelledError("Run cancelled")
    except Exception as exc:
        # The postprocess stage takes the store out of the context once the
        # results are in place; from then on the run is complete.
        if ctx["result_store"] is not None:
            result_store.discard()
            status = "cancelled" if isinstance(exc, CancelledError) else "error"
            _end_progress(run_dir / "progress.json", status)
            # The manifest of an earlier result must keep describing that result.
            if not results_path.exists():
                record(status)
            raise
    _remove_derived_files(run_dir)
    record("success")


def _end_progress(path: Path, status: str) -> None:
    """Replace the status of an unfinished progress report."""
    with suppress(OSError, ValueError):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") == "running":
            payload["status"] = status
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(path)


def _remove_derived_files(run_dir: Path) -> None:
    """Delete the QC output of the replaced result, which would look current."""
    for pattern in _DERIVED_FILES:
        for path in run_dir.glob(pattern):
            with suppress(OSError):
                path.unlink()
