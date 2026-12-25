"""Implementation of the QC summary, noise floor and sensitivity commands."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore, validate_run_id
from openfcd.pipeline.qc import (
    eta_noise_summary,
    parameter_sensitivity_report,
    save_qc_summary_figure,
    write_noise_summary,
)


def _latest_run_id(store: FileSessionStore) -> str:
    run_id = store.latest_run_id()
    if run_id is None:
        raise RuntimeError("no run has results")
    return run_id


def _computed_frames(results: HDF5ResultStore) -> list[int]:
    """Return the frames that have a height field, or raise if there is none."""
    frame_ids = [
        frame_id
        for frame_id in results.list_frames("default")
        if results.read_frame_attrs("default", frame_id).get("status") != "error"
    ]
    if not frame_ids:
        raise RuntimeError("no frame results found")
    return frame_ids


def _selected_frame(results: HDF5ResultStore, frame: int | None) -> int:
    """Return ``frame``, by default the first one, if it has a height field."""
    computed = _computed_frames(results)
    if frame is None:
        return computed[0]
    if frame in computed:
        return frame
    if frame in results.list_frames("default"):
        reason = results.read_frame_attrs("default", frame).get("message")
        raise RuntimeError(f"frame {frame} has no height field: {reason}")
    raise RuntimeError(f"frame {frame} is not part of the run")


def _open_results(
    project_path: Path, run: str | None
) -> tuple[FileSessionStore, HDF5ResultStore, str]:
    store = FileSessionStore.open(project_path, read_only=True)
    run_id = validate_run_id(run or _latest_run_id(store))
    h5_path = store._dir / "runs" / run_id / "results.h5"
    if not h5_path.exists():
        store.close()
        raise RuntimeError(f"results not found: {h5_path}")
    return store, HDF5ResultStore.open(h5_path, "r"), run_id


def _frame_image(store: FileSessionStore, results: HDF5ResultStore, frame_id: int):
    frame_path = results.read_frame_attrs("default", frame_id).get("frame_path")
    if not frame_path:
        return None
    path = Path(str(frame_path))
    if not path.is_absolute():
        path = Path(store.project.data.frames_dir) / path
    if not path.exists():
        return None
    from openfcd.pipeline.compute import load_gray

    return load_gray(path)


def qc_summary_cmd(
    project_path: Path,
    run: str | None,
    frame: int | None,
    output: Path | None,
    output_dir: Path | None,
    all_frames: bool,
) -> None:
    """Render QC summary figures for one frame, or all computed frames, of a run."""
    store, results, run_id = _open_results(project_path, run)
    try:
        selected = _computed_frames(results) if all_frames else [_selected_frame(results, frame)]
        if all_frames:
            out_dir = output_dir or (store._dir / "runs" / run_id / "qc")
            out_dir.mkdir(parents=True, exist_ok=True)
            for fid in selected:
                save_qc_summary_figure(
                    results,
                    "default",
                    fid,
                    out_dir / f"frame_{fid:06d}_qc.png",
                    image=_frame_image(store, results, fid),
                )
            typer.echo(
                json.dumps({"run_id": run_id, "frames": selected, "output_dir": str(out_dir)})
            )
        else:
            out = output or (store._dir / "runs" / run_id / f"frame_{selected[0]:06d}_qc.png")
            save_qc_summary_figure(
                results,
                "default",
                selected[0],
                out,
                image=_frame_image(store, results, selected[0]),
            )
            typer.echo(json.dumps({"run_id": run_id, "frame": selected[0], "output": str(out)}))
    finally:
        results.close()
        store.close()


def noise_floor_cmd(
    project_path: Path,
    frames: str | None,
    run_id: str | None,
    workers: int,
    output: Path | None,
    hdf5_output: Path | None,
    from_run: str | None,
) -> None:
    """Write noise statistics of a flat-water run, which is computed unless ``from_run`` is set."""
    if from_run is None:
        from openfcd.cli.cmd_run import run_cmd

        run_id = run_id or "flat-water-noise"
        try:
            run_cmd(
                project_path=project_path,
                workers=workers,
                frames=frames,
                run_id=run_id,
                json_output=False,
            )
        except typer.Exit as exc:
            if exc.exit_code != 0:
                raise
        from_run = run_id

    store, results, resolved = _open_results(project_path, from_run)
    try:
        summary = eta_noise_summary(results, "default")
        summary["run_id"] = resolved
        json_path = output or (store._dir / "runs" / resolved / "noise_floor_summary.json")
        h5_path = hdf5_output or (store._dir / "runs" / resolved / "noise_floor_summary.h5")
        write_noise_summary(summary, json_path, h5_path)
        typer.echo(json.dumps(summary, sort_keys=True))
    finally:
        results.close()
        store.close()


def sensitivity_cmd(
    project_path: Path,
    run: str | None,
    frame: int | None,
    output: Path | None,
) -> None:
    """Write the calibration sensitivity report of one frame as JSON."""
    store, results, run_id = _open_results(project_path, run)
    try:
        fid = _selected_frame(results, frame)
        report = parameter_sensitivity_report(
            results.read_frame("default", fid),
            results.read_frame_attrs("default", fid),
        )
        report["run_id"] = run_id
        report["frame_id"] = fid
        out = output or (store._dir / "runs" / run_id / f"frame_{fid:06d}_sensitivity.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        typer.echo(json.dumps({"run_id": run_id, "frame": fid, "output": str(out)}))
    finally:
        results.close()
        store.close()
