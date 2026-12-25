"""OpenFCD command-line interface."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import typer
from typer.core import TyperGroup

from openfcd.cli.cmd_postprocess import postprocess_cmd


class _Commands(TyperGroup):
    """Report invalid input, such as a missing file, in one line without a traceback."""

    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except BrokenPipeError:
            raise
        except (OSError, ValueError) as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc


app = typer.Typer(
    name="openfcd",
    cls=_Commands,
    help="Fast Checkerboard Demodulation pipeline",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print version."""
    import openfcd

    typer.echo(openfcd.__version__)


@app.command()
def new(
    name: str = typer.Argument(..., help="Project name"),
    path: Path | None = typer.Argument(None, help="Project directory [default: ./NAME.ofcd]"),
    image_folder: Path | None = typer.Option(
        None, "--image-folder", help="Folder that contains the recorded frames"
    ),
    pattern: str | None = typer.Option(
        None, "--pattern", help="Glob pattern that selects the frames, e.g. 'Img*.jpg'"
    ),
) -> None:
    """Create a new .ofcd project directory."""
    from openfcd.io.store import FileSessionStore

    if image_folder is not None and not image_folder.is_dir():
        raise typer.BadParameter(f"Image folder not found: {image_folder}")
    project_path = path if path is not None else Path(f"{name}.ofcd")
    if (project_path / "project.yaml").exists():
        raise typer.BadParameter(f"Project already exists: {project_path}")

    store = FileSessionStore.new(project_path, name)
    if image_folder is not None:
        store.project.data.frames_dir = str(image_folder.resolve())
    if pattern is not None:
        store.project.data.pattern = pattern
    store.project.to_yaml(project_path / "project.yaml")
    typer.echo(f"Created project '{name}' at {project_path}")


@app.command()
def open(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
) -> None:
    """Load and print project summary."""
    from openfcd.io.store import FileSessionStore

    store = FileSessionStore.open(project_path)
    project = store.project
    typer.echo(f"Name: {project.name}")
    typer.echo(f"Created: {project.created}")
    typer.echo(f"Format version: {project.format_version}")
    typer.echo(f"Geometry preset: {project.geometry.optical_stack.preset}")
    typer.echo(f"Frames dir: {project.data.frames_dir}")
    typer.echo(f"Pattern: {project.data.pattern}")
    store.close()


@app.command()
def validate(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
) -> None:
    """Validate project.yaml schema. Exit 0 if OK, exit 2 if invalid."""
    from openfcd.io.project import ProjectModel
    from openfcd.pipeline.inputs import build_geom_params

    try:
        project = ProjectModel.from_yaml(project_path / "project.yaml")
    except Exception as exc:
        typer.echo(f"Validation error: {exc}", err=True)
        raise typer.Exit(code=2)
    typer.echo("Project schema is valid.")
    try:
        build_geom_params(project)
    except ValueError as exc:
        typer.echo(f"The project cannot be run yet: {exc}", err=True)


def _reference_frames(project, selection: str) -> list[Path]:
    from openfcd.io.image import scan_frames
    from openfcd.pipeline.stages.preprocess import _filter_frames

    frames = scan_frames(project.data.frames_dir, project.data.pattern)
    if not selection:
        return frames
    if ":" not in selection:
        raise typer.BadParameter("frame selection must be START:END")
    return _filter_frames(frames, selection)


def _write_reference_progress(path: Path, payload: dict) -> None:
    """Atomically write the progress of a reference build for external monitors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


@app.command("reference-import")
def reference_import(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project"),
    image: Path = typer.Argument(..., help="Single reference image"),
    candidate_id: str = typer.Option(..., "--id", help="ID of the new candidate"),
    label: str = typer.Option("", help="Display label"),
) -> None:
    """Import a single image as a reference candidate without activating it."""
    from openfcd.core.reference_candidates import register_candidate, write_candidate
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.compute import load_gray

    store = FileSessionStore.open(project_path)
    try:
        array = load_gray(image)
        candidate = write_candidate(
            project_path,
            candidate_id=candidate_id,
            label=label or image.name,
            kind="single",
            array=array,
            mask=None,
            graph={
                "nodes": [
                    {
                        "kind": "single_import",
                        "source": str(image),
                        "sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                    }
                ]
            },
        )
        register_candidate(store.project, candidate)
        store.save()
        typer.echo(f"Imported reference candidate {candidate_id}. Review it before activation.")
    finally:
        store.close()


@app.command("reference-build")
def reference_build(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project"),
    candidate_id: str = typer.Option(..., "--id", help="ID of the new candidate"),
    frames: str = typer.Option("", help="Frame range START:END (default: all frames)"),
    label: str = typer.Option("", help="Display label"),
    progress_file: Path | None = typer.Option(
        None, "--progress-file", help="JSON file that receives the build progress"
    ),
) -> None:
    """Build a reference candidate by averaging frames with the body masked out."""
    from openfcd.core.reference_candidates import (
        assess_candidate,
        build_masked_mean,
        frames_missing_body_masks,
        register_candidate,
        write_candidate,
    )
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.scale import body_padding_px, project_scale

    store = FileSessionStore.open(project_path)
    try:
        source_frames = _reference_frames(store.project, frames)
        missing_masks = frames_missing_body_masks(source_frames, store.annotation)
        if missing_masks:
            raise typer.BadParameter(
                f"{len(missing_masks)} source frames have no body mask. "
                "Create and review them with auto-mask first."
            )
        pad = body_padding_px(store.annotation, project_scale(store.project, project_path))
        total = len(source_frames)

        def progress(done: int, count: int) -> None:
            if progress_file is None or (done % 25 and done != count):
                return
            _write_reference_progress(
                progress_file,
                {
                    "schema_version": 1,
                    "status": "running",
                    "stage": "masked_stream_mean",
                    "candidate_id": candidate_id,
                    "frames_done": done,
                    "frames_total": count,
                    "pad_px": pad,
                },
            )

        if progress_file is not None:
            _write_reference_progress(
                progress_file,
                {
                    "schema_version": 1,
                    "status": "running",
                    "stage": "preflight",
                    "candidate_id": candidate_id,
                    "frames_done": 0,
                    "frames_total": total,
                    "pad_px": pad,
                },
            )
        array, coverage, build = build_masked_mean(
            source_frames,
            store.annotation,
            pad_px=pad,
            progress=progress,
        )
        if progress_file is not None:
            _write_reference_progress(
                progress_file,
                {
                    "schema_version": 1,
                    "status": "running",
                    "stage": "carrier_envelope_reconstruction",
                    "candidate_id": candidate_id,
                    "frames_done": total,
                    "frames_total": total,
                    "pad_px": pad,
                },
            )
        graph = {
            "nodes": [
                {"kind": "sources", "selection": frames or "all", "count": len(source_frames)},
                {"kind": "per_frame_masks", "pad_px": pad},
                {"kind": "masked_stream_mean", **build},
                {
                    "kind": "edge_residual_occluders",
                    "frames": build.get("edge_occluder_frames", 0),
                    "fraction": build.get("edge_occluder_fraction", 0.0),
                },
                {
                    "kind": "carrier_envelope_reconstruction",
                    "coverage_fraction": build["coverage_fraction"],
                },
            ]
        }
        candidate = write_candidate(
            project_path,
            candidate_id=candidate_id,
            label=label or f"masked mean ({len(source_frames)} frames)",
            kind="masked_mean_reconstructed",
            array=array,
            mask=coverage,
            graph=graph,
        )
        report = assess_candidate(project_path, candidate, [])
        register_candidate(store.project, candidate)
        store.save()
        if progress_file is not None:
            _write_reference_progress(
                progress_file,
                {
                    "schema_version": 1,
                    "status": "complete",
                    "stage": "complete",
                    "candidate_id": candidate_id,
                    "frames_done": total,
                    "frames_total": total,
                    "pad_px": pad,
                    "compatibility": report["status"],
                },
            )
        summary = {key: value for key, value in build.items() if key != "sources"}
        typer.echo(
            json.dumps({"candidate": candidate_id, "compatibility": report["status"], **summary})
        )
    except Exception as exc:
        if progress_file is not None:
            _write_reference_progress(
                progress_file,
                {
                    "schema_version": 1,
                    "status": "failed",
                    "stage": "failed",
                    "candidate_id": candidate_id,
                    "error": str(exc),
                },
            )
        raise
    finally:
        store.close()


@app.command("reference-assess")
def reference_assess(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project"),
    candidate_id: str = typer.Option(..., "--id", help="Candidate id"),
    frames: str = typer.Option(
        "", help="Range START:END of still-water frames used for the assessment"
    ),
) -> None:
    """Report how well one reference candidate matches the project."""
    from openfcd.core.reference_candidates import assess_candidate
    from openfcd.io.store import FileSessionStore

    store = FileSessionStore.open(project_path)
    try:
        candidate = next(
            (item for item in store.project.reference.candidates if item.get("id") == candidate_id),
            None,
        )
        if candidate is None:
            raise typer.BadParameter(f"Unknown candidate: {candidate_id}")
        # Which frames are static cannot be inferred, so an empty selection
        # means no evaluation frames rather than all frames.
        evaluation_paths = _reference_frames(store.project, frames) if frames else []
        report = assess_candidate(project_path, candidate, evaluation_paths)
        store.save()
        typer.echo(json.dumps(report, indent=2))
    finally:
        store.close()


@app.command("reference-activate")
def reference_activate(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project"),
    candidate_id: str = typer.Option(..., "--id", help="ID of the approved candidate"),
) -> None:
    """Activate an approved candidate; runs that used another reference become STALE."""
    from openfcd.core.reference_candidates import activate_candidate
    from openfcd.io.store import FileSessionStore

    store = FileSessionStore.open(project_path)
    try:
        try:
            activate_candidate(store.project, candidate_id)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        store.save()
        typer.echo(
            f"Active reference candidate: {candidate_id}. "
            "Runs that used another reference are now stale."
        )
    finally:
        store.close()


@app.command("reference-review")
def reference_review(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project"),
    candidate_id: str = typer.Option(..., "--id", help="Candidate id"),
    note: str = typer.Option("", help="Review note"),
) -> None:
    """Approve a reference candidate, which is required before activation."""
    from openfcd.core.reference_candidates import approve_candidate
    from openfcd.io.store import FileSessionStore

    store = FileSessionStore.open(project_path)
    try:
        candidate = next(
            (item for item in store.project.reference.candidates if item.get("id") == candidate_id),
            None,
        )
        if candidate is None:
            raise typer.BadParameter(f"Unknown candidate: {candidate_id}")
        approve_candidate(candidate, note=note)
        store.save()
        typer.echo(f"Approved reference candidate: {candidate_id}")
    finally:
        store.close()


@app.command("attach-results")
def attach_results(
    project_path: Path = typer.Argument(
        ..., help="Project (.ofcd directory) that receives the runs"
    ),
    results_path: Path = typer.Argument(
        ..., help="Result package, project, run directory or results.h5"
    ),
    run_id: str | None = typer.Option(
        None,
        "--run-id",
        help="Attach only this run, or the new name if the source holds a single run",
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace a run that already exists in the project"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON summary"),
) -> None:
    """Attach externally computed run results to a complete project."""
    from openfcd.io.run_attach import attach_run_results

    try:
        attached = attach_run_results(
            project_path,
            results_path,
            run_id=run_id,
            overwrite=overwrite,
        )
    except Exception as exc:
        typer.echo(f"Attach results error: {exc}", err=True)
        raise typer.Exit(code=2)

    payload = {
        "project": str(project_path),
        "source": str(results_path),
        "attached": [
            {
                "run_id": item.run_id,
                "source": str(item.source),
                "destination": str(item.destination),
                "result_size_bytes": item.result_size_bytes,
            }
            for item in attached
        ],
        "last_run_id": attached[-1].run_id if attached else None,
    }
    if json_output:
        typer.echo(json.dumps(payload, indent=2))
    else:
        for item in attached:
            typer.echo(
                f"Attached run {item.run_id}: {item.destination} ({item.result_size_bytes} bytes)"
            )
        if attached:
            typer.echo(f"Latest run: {attached[-1].run_id}")


@app.command("benchmark")
def benchmark(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    frames: str | None = typer.Option(
        None, help="Frame range or filter to sample from (e.g. '0:1200')"
    ),
    sample_frames: int = typer.Option(6, min=1, help="Number of evenly spaced frames to compute"),
    max_workers: int = typer.Option(
        0, min=0, help="Largest worker count to try (0 = chosen from the hardware)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
) -> None:
    """Find the fastest worker count that reproduces serial results exactly.

    The profile is saved in the project. ``run`` with automatic workers uses it
    as long as the machine, the reference and the compute inputs still match. No
    run results are written.
    """
    from openfcd.cli.cmd_benchmark import benchmark_workers_cmd

    try:
        benchmark_workers_cmd(project_path, frames, sample_frames, max_workers, json_output)
    except Exception as exc:
        typer.echo(f"Benchmark error: {exc}", err=True)
        raise typer.Exit(code=2)


@app.command()
def run(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    workers: int = typer.Option(
        -1, help="Parallel workers (-1 = automatic, from a matching benchmark if there is one)"
    ),
    frames: str | None = typer.Option(
        None, help="Frame range filter (e.g. '0:100' or 'Img200*.jpg')"
    ),
    run_id: str | None = typer.Option(None, help="Run ID (default: run-YYYYMMDD-HHMMSS)"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON lines"),
    hdf5_compression: str | None = typer.Option(
        None, help="Lossless result compression: none or gzip (default: project setting)"
    ),
    hdf5_compression_level: int | None = typer.Option(
        None, min=0, max=9, help="Gzip level 0-9 (default: project setting)"
    ),
    hdf5_storage_dtype: str | None = typer.Option(
        None, help="Number format of stored maps: float64 or float32 (default: project setting)"
    ),
    qc_map_policy: str | None = typer.Option(
        None, help="Frames that keep their QC maps: all or sampled (default: project setting)"
    ),
    qc_map_samples: int | None = typer.Option(
        None,
        min=1,
        help="Number of evenly spaced frames that keep QC maps (default: project setting)",
    ),
) -> None:
    """Compute the height fields of a project and save them as runs/RUN_ID/results.h5."""
    from openfcd.cli.cmd_run import run_cmd as _run_impl

    _run_impl(
        project_path=project_path,
        workers=workers,
        frames=frames,
        run_id=run_id,
        json_output=json_output,
        hdf5_compression=hdf5_compression,
        hdf5_compression_level=hdf5_compression_level,
        hdf5_storage_dtype=hdf5_storage_dtype,
        qc_map_policy=qc_map_policy,
        qc_map_samples=qc_map_samples,
    )


@app.command()
def replay(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    run: str | None = typer.Option(None, help="Run ID (default: latest)"),
    figure: str | None = typer.Option(None, help="Figure ID to render (eta_heatmap, etc.)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Figure output path"),
    json_output: bool = typer.Option(False, "--json", help="Output results as JSON"),
) -> None:
    """Replay a previous run's results (no recomputation)."""
    from openfcd.cli.cmd_replay import replay_cmd as _replay_impl

    _replay_impl(
        project_path=project_path, run=run, figure=figure, output=output, json_output=json_output
    )


@app.command("calibrate-grid")
def calibrate_grid(
    image: Path = typer.Argument(..., help="Checkerboard image to mark"),
    cells: float = typer.Option(
        ..., "--cells", help="Number of checker cells between the two marked endpoints"
    ),
    cell_mm: float = typer.Option(1.2, "--cell-mm", help="Physical checker cell size in mm"),
    points: str | None = typer.Option(
        None, "--points", help="Non-interactive endpoints: x1,y1,x2,y2"
    ),
    compare_px_per_mm: float | None = typer.Option(
        None,
        "--compare-px-per-mm",
        help="Existing scale in px/mm to compare with",
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
) -> None:
    """Measure the image scale in px/mm by marking a known checkerboard span."""
    from openfcd.cli.cmd_calibrate import calibrate_grid_cmd

    try:
        calibrate_grid_cmd(
            image=image,
            cells=cells,
            cell_mm=cell_mm,
            points=points,
            compare_px_per_mm=compare_px_per_mm,
            json_output=json_output,
        )
    except Exception as exc:
        typer.echo(f"Calibration error: {exc}", err=True)
        raise typer.Exit(code=2)


@app.command("auto-mask")
def auto_mask(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    backend: str = typer.Option(
        "sam2",
        help="Name of the mask backend; any other than sam2 needs --backend-command",
    ),
    backend_command: str | None = typer.Option(
        None, "--backend-command", help="Command that runs the backend"
    ),
    checkpoint: str = typer.Option("", help="Model checkpoint used by the backend"),
    backend_options: str | None = typer.Option(
        None,
        "--backend-options",
        help="JSON object with backend options, e.g. model_cfg or device",
    ),
    fit_mode: str | None = typer.Option(
        None,
        "--fit-mode",
        help="Outline fit: edge or box (default: project setting)",
    ),
    edge_simplify_tolerance: float = typer.Option(
        2.0,
        "--edge-simplify-tolerance",
        help="Contour simplification tolerance for --fit-mode edge",
    ),
    edge_max_vertices: int = typer.Option(
        128,
        "--edge-max-vertices",
        help="Maximum vertices for --fit-mode edge",
    ),
    box_method: str | None = typer.Option(
        None,
        "--box-method",
        help="Box fit method: min_area_rect (aligned with the principal axes of the mask) "
        "or axis_aligned (default: project setting)",
    ),
    overwrite: bool = typer.Option(
        False, help="Also replace the manual anchor outlines with the backend result"
    ),
    json_output: bool = typer.Option(False, "--json", help="Output JSON summary"),
) -> None:
    """Outline the body in every frame, starting from a few manual anchors."""
    from openfcd.cli.cmd_auto_mask import auto_mask_cmd

    auto_mask_cmd(
        project_path,
        backend,
        backend_command,
        checkpoint,
        backend_options,
        fit_mode,
        edge_simplify_tolerance,
        edge_max_vertices,
        box_method,
        overwrite,
        json_output,
    )


@app.command("auto-mask-review")
def auto_mask_review(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Review PNG output path"),
    max_frames: int = typer.Option(24, help="Maximum frames to include in the review sheet"),
    mode: str = typer.Option("sample", help="Frame selection mode: sample, needs-review, or all"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON summary"),
) -> None:
    """Render a PNG review sheet for auto-mask polygons."""
    from openfcd.cli.cmd_auto_mask import auto_mask_review_cmd

    auto_mask_review_cmd(project_path, output, max_frames, mode, json_output)


@app.command("auto-mask-confirm")
def auto_mask_confirm(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    frame_name: str = typer.Argument(..., help="Frame filename to mark confirmed"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON summary"),
) -> None:
    """Mark one frame of the auto-mask report as confirmed."""
    from openfcd.cli.cmd_auto_mask import auto_mask_confirm_cmd

    auto_mask_confirm_cmd(project_path, frame_name, json_output)


@app.command("qc-summary")
def qc_summary(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    run: str | None = typer.Option(None, help="Run ID (default: latest)"),
    frame: int | None = typer.Option(None, help="Frame ID (default: first frame)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Single-frame QC PNG output"),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", help="Directory for --all QC PNGs"
    ),
    all_frames: bool = typer.Option(False, "--all", help="Render QC summary PNGs for all frames"),
) -> None:
    """Render QC summary figures from an existing run."""
    from openfcd.cli.cmd_qc import qc_summary_cmd

    try:
        qc_summary_cmd(project_path, run, frame, output, output_dir, all_frames)
    except Exception as exc:
        typer.echo(f"QC summary error: {exc}", err=True)
        raise typer.Exit(code=2)


@app.command("noise-floor")
def noise_floor(
    project_path: Path = typer.Argument(..., help="Path to flat-water .ofcd project directory"),
    frames: str | None = typer.Option(None, help="Frame range or filter for the flat-water run"),
    run_id: str | None = typer.Option(None, help="Run ID for a new flat-water run"),
    workers: int = typer.Option(-1, help="Parallel workers (-1 = automatic)"),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Noise-floor JSON summary path"
    ),
    hdf5_output: Path | None = typer.Option(
        None, "--hdf5-output", help="Noise-floor HDF5 summary path"
    ),
    from_run: str | None = typer.Option(
        None, "--from-run", help="Analyze an existing run instead of recomputing"
    ),
) -> None:
    """Run or analyze a flat-water sequence and write its noise statistics."""
    from openfcd.cli.cmd_qc import noise_floor_cmd

    try:
        noise_floor_cmd(project_path, frames, run_id, workers, output, hdf5_output, from_run)
    except typer.Exit:
        raise
    except Exception as exc:
        typer.echo(f"Noise-floor error: {exc}", err=True)
        raise typer.Exit(code=2)


@app.command("sensitivity")
def sensitivity(
    project_path: Path = typer.Argument(..., help="Path to .ofcd project directory"),
    run: str | None = typer.Option(None, help="Run ID (default: latest)"),
    frame: int | None = typer.Option(None, help="Frame ID (default: first frame)"),
    output: Path | None = typer.Option(None, "--output", "-o", help="Sensitivity JSON output"),
) -> None:
    """Estimate eta amplitude sensitivity to calibration parameter perturbations."""
    from openfcd.cli.cmd_qc import sensitivity_cmd

    try:
        sensitivity_cmd(project_path, run, frame, output)
    except Exception as exc:
        typer.echo(f"Sensitivity error: {exc}", err=True)
        raise typer.Exit(code=2)


project_app = typer.Typer(name="project", help="Project management")


@project_app.command("info")
def project_info(project_path: Path = typer.Argument(...)) -> None:
    """Print project.yaml summary."""
    from openfcd.cli.cmd_project import project_info_cmd as _info_impl

    _info_impl(project_path=project_path)


@project_app.command("runs")
def project_runs(project_path: Path = typer.Argument(...)) -> None:
    """List all runs and mark those computed with other settings as stale."""
    from openfcd.cli.cmd_project import project_runs_cmd as _runs_impl

    _runs_impl(project_path=project_path)


@project_app.command("fingerprint")
def project_fingerprint(project_path: Path = typer.Argument(...)) -> None:
    """Print the fingerprint of the current settings."""
    from openfcd.cli.cmd_project import project_fingerprint_cmd as _fp_impl

    _fp_impl(project_path=project_path)


app.add_typer(project_app)
app.command("postprocess")(postprocess_cmd)
