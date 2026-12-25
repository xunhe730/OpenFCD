"""Implementation of the ``openfcd run`` command.

Exit codes: 0 on success, 1 if cancelled, 2 on error.
"""

from __future__ import annotations

import signal
from datetime import UTC, datetime
from pathlib import Path

import typer

from openfcd.cli._output import format_progress, stage_event_to_json
from openfcd.io.store import FileSessionStore, validate_run_id
from openfcd.pipeline.base import CancelledError, CancelToken, StageEvent
from openfcd.pipeline.runner import execute_run


def run_cmd(
    project_path: Path,
    workers: int = -1,
    frames: str | None = None,
    run_id: str | None = None,
    json_output: bool = False,
    hdf5_compression: str | None = None,
    hdf5_compression_level: int | None = None,
    hdf5_storage_dtype: str | None = None,
    qc_map_policy: str | None = None,
    qc_map_samples: int | None = None,
) -> None:
    """Run the pipeline on a project and write ``runs/<run_id>/results.h5``.

    Storage options left at None use the project settings, and frames disabled in
    the project are skipped. A run that fails or is cancelled leaves an existing
    result of the same ID in place.
    """
    if run_id is None:
        run_id = f"run-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    try:
        validate_run_id(run_id)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    store = FileSessionStore.open(project_path)
    project = store.project

    def setting(value, name: str):
        return getattr(project.run, name) if value is None else value

    compression = setting(hdf5_compression, "hdf5_compression")
    if compression not in {"none", "gzip"}:
        raise typer.BadParameter("HDF5 compression must be 'none' or 'gzip'")
    compression_level = setting(hdf5_compression_level, "hdf5_compression_level")
    storage_dtype = setting(hdf5_storage_dtype, "hdf5_storage_dtype")
    if storage_dtype not in {"float64", "float32"}:
        raise typer.BadParameter("HDF5 storage dtype must be 'float64' or 'float32'")
    map_policy = setting(qc_map_policy, "qc_map_policy")
    if map_policy not in {"all", "sampled"}:
        raise typer.BadParameter("QC map policy must be 'all' or 'sampled'")
    map_samples = setting(qc_map_samples, "qc_map_samples")
    if map_samples < 1:
        raise typer.BadParameter("QC map samples must be at least 1")

    settings = project.run.model_copy(
        update={
            "hdf5_compression": compression,
            "hdf5_compression_level": compression_level,
            "hdf5_storage_dtype": storage_dtype,
            "qc_map_policy": map_policy,
            "qc_map_samples": map_samples,
        }
    )

    failed_frames: list[str] = []

    def report(event: StageEvent) -> None:
        if event.metrics.get("errors", 0) > len(failed_frames) and "frame" in event.metrics:
            failed_frames.append(event.metrics["frame"])
        typer.echo(stage_event_to_json(event) if json_output else format_progress(event))

    cancel_token = CancelToken()
    exit_code = 0
    original_handler = signal.signal(signal.SIGINT, lambda signum, frame: cancel_token.cancel())
    try:
        execute_run(
            store,
            run_id,
            settings=settings,
            workers=workers,
            cancel=cancel_token,
            on_event=report,
            frames_filter=frames,
            disabled_frame_indices=project.data.disabled_frame_indices,
        )
        if failed_frames:
            names = ", ".join(failed_frames[:5]) + (", ..." if len(failed_frames) > 5 else "")
            typer.echo(f"Frames without a result: {len(failed_frames)} ({names})", err=True)
        if not json_output:
            typer.echo(f"Results: {project_path / 'runs' / run_id / 'results.h5'}")
    except CancelledError:
        typer.echo("Run cancelled", err=True)
        exit_code = 1
    except Exception as exc:  # noqa: BLE001 -- top-level CLI guard
        typer.echo(f"Pipeline error: {exc}", err=True)
        exit_code = 2
    finally:
        signal.signal(signal.SIGINT, original_handler)
        store.close()
    raise typer.Exit(code=exit_code)
