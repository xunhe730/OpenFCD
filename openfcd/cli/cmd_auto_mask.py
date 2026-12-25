"""Implementation of the ``openfcd auto-mask`` commands."""

from __future__ import annotations

import json
from pathlib import Path

import typer


def auto_mask_cmd(
    project_path: Path,
    backend: str = "sam2",
    backend_command: str | None = None,
    checkpoint: str = "",
    backend_options: str | None = None,
    fit_mode: str | None = None,
    edge_simplify_tolerance: float = 2.0,
    edge_max_vertices: int = 128,
    box_method: str | None = None,
    overwrite: bool = False,
    json_output: bool = False,
) -> None:
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    try:
        options = json.loads(backend_options) if backend_options else None
        if options is not None and not isinstance(options, dict):
            raise ValueError("--backend-options must be a JSON object")
        summary = run_auto_mask(
            project_path,
            backend=backend,
            backend_command=backend_command,
            checkpoint=checkpoint,
            overwrite=overwrite,
            backend_options=options,
            fit_mode=fit_mode,
            edge_simplify_tolerance=edge_simplify_tolerance,
            edge_max_vertices=edge_max_vertices,
            box_method=box_method,
        )
    except Exception as exc:
        typer.echo(f"Auto-mask error: {exc}", err=True)
        raise typer.Exit(code=2)
    if json_output:
        typer.echo(json.dumps(summary, sort_keys=True))
    else:
        typer.echo(
            f"Auto-mask wrote {summary['frames_written']}/{summary['frames_total']} frames; "
            f"needs_review={summary['needs_review_count']}; report={summary['report']}"
        )


def auto_mask_review_cmd(
    project_path: Path,
    output: Path | None = None,
    max_frames: int = 24,
    mode: str = "sample",
    json_output: bool = False,
) -> None:
    from openfcd.pipeline.auto_mask_review import render_auto_mask_review

    try:
        summary = render_auto_mask_review(
            project_path, output=output, max_frames=max_frames, mode=mode
        )
    except Exception as exc:
        typer.echo(f"Auto-mask review error: {exc}", err=True)
        raise typer.Exit(code=2)
    payload = summary.__dict__
    if json_output:
        typer.echo(json.dumps(payload, sort_keys=True))
    else:
        typer.echo(
            f"Auto-mask review rendered {summary.frames_rendered} frames; "
            f"needs_review={summary.needs_review_count}; output={summary.output}"
        )


def auto_mask_confirm_cmd(
    project_path: Path,
    frame_name: str,
    json_output: bool = False,
) -> None:
    from openfcd.pipeline.auto_mask_review import confirm_auto_mask_frame

    try:
        record = confirm_auto_mask_frame(project_path, frame_name)
    except Exception as exc:
        typer.echo(f"Auto-mask confirm error: {exc}", err=True)
        raise typer.Exit(code=2)
    if json_output:
        typer.echo(json.dumps(record, sort_keys=True))
    else:
        typer.echo(f"Auto-mask confirmed {frame_name}")
