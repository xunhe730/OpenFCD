"""Implementation of ``openfcd postprocess``: recompute wave statistics of a run.

The results file is copied to ``results.h5.recompute.tmp``, updated there and
atomically renamed over the original, which is never modified in place. An
interrupted or failed command can leave the temporary file behind; delete it
manually.
"""

from __future__ import annotations

from pathlib import Path

import typer

from openfcd.io.store import FileSessionStore
from openfcd.pipeline.wave_stats_pipeline import recompute_into_existing_run


def postprocess_cmd(
    ofcd_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    run_id: str | None = typer.Option(None, "--run", help="Run id (default: latest)"),
) -> None:
    """Recompute the wave statistics of an existing run from its height fields."""
    session = FileSessionStore.open(ofcd_path, read_only=True)
    try:
        annotation = session.annotation
        runs = session.list_runs()
        latest_run_id = session.latest_run_id()
    finally:
        session.close()

    if annotation.wave_stats is None or not any(annotation.wave_stats.segments_by_frame.values()):
        typer.echo("The project has no wave segments; nothing to postprocess.")
        raise typer.Exit(0)

    if not runs:
        typer.echo("No runs found in project.", err=True)
        raise typer.Exit(1)

    if run_id is None:
        target_run = latest_run_id or runs[-1]["run_id"]
    else:
        available = [r["run_id"] for r in runs]
        if run_id not in available:
            typer.echo(f"Run '{run_id}' not found. Available: {available}", err=True)
            raise typer.Exit(1)
        target_run = run_id

    h5_path = ofcd_path / "runs" / target_run / "results.h5"
    if not h5_path.exists():
        typer.echo(f"results.h5 not found at: {h5_path}", err=True)
        raise typer.Exit(1)

    typer.echo(f"Postprocessing run '{target_run}' …")

    ok = recompute_into_existing_run(h5_path, annotation)
    if not ok:
        typer.echo("No wave statistics written: no profile line, or no segment on these frames.")
        return
    typer.echo(f"Done — results.h5 updated for run '{target_run}'.")
