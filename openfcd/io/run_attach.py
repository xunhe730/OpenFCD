"""Attach externally computed run folders to a complete ``.ofcd`` project.

Batch jobs may return only ``runs/<run_id>/results.h5``, while the GUI reads
results from inside the project that holds the frames and annotations.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from openfcd.io.store import FileSessionStore, validate_run_id


@dataclass(frozen=True)
class AttachedRun:
    """One run attached to a project."""

    run_id: str
    source: Path
    destination: Path
    result_size_bytes: int


def _has_result(run_dir: Path) -> bool:
    return (run_dir / "results.h5").is_file()


def discover_result_runs(results_path: str | Path, run_id: str | None = None) -> list[Path]:
    """Return source run directories containing ``results.h5``.

    ``results_path`` may be a run directory or its ``results.h5``, a directory
    with ``runs/<run_id>/`` inside, or a directory of run directories.
    ``run_id`` selects by name, but is ignored if only one run is found.
    """

    source = Path(os.path.abspath(results_path))
    if source.is_file() and source.name == "results.h5":
        source = source.parent
    if not source.exists():
        raise FileNotFoundError(f"Results path not found: {source}")

    candidates: list[Path]
    if source.is_dir() and _has_result(source):
        candidates = [source]
    elif source.is_dir() and (source / "runs").is_dir():
        runs_root = source / "runs"
        candidates = [
            item for item in sorted(runs_root.iterdir()) if item.is_dir() and _has_result(item)
        ]
    elif source.is_dir():
        candidates = [
            item for item in sorted(source.iterdir()) if item.is_dir() and _has_result(item)
        ]
    else:
        candidates = []

    if run_id:
        candidates = [item for item in candidates if item.name == run_id or len(candidates) == 1]
    if not candidates:
        suffix = f" for run {run_id!r}" if run_id else ""
        raise ValueError(f"No run results found under {source}{suffix}")
    return candidates


def _copy_run_dir(source: Path, destination: Path, *, overwrite: bool) -> None:
    if destination.exists():
        if not overwrite:
            raise FileExistsError(
                f"Target run already exists: {destination}. Use --overwrite to replace it."
            )
    # Copy first, so that a failed copy leaves the existing run untouched.
    incoming = destination.with_name(f".{destination.name}.incoming")
    shutil.rmtree(incoming, ignore_errors=True)
    try:
        shutil.copytree(source, incoming)
        if destination.exists():
            shutil.rmtree(destination)
        incoming.rename(destination)
    except BaseException:
        shutil.rmtree(incoming, ignore_errors=True)
        raise


def _ensure_manifest(
    run_dir: Path,
    *,
    run_id: str,
    source: Path,
    config_fingerprint: str,
) -> None:
    manifest_path = run_dir / "manifest.yaml"
    payload: dict = {}
    if manifest_path.exists():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                payload = loaded
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            payload = {}

    changed = payload.get("run_id") != run_id
    payload["run_id"] = run_id
    defaults = {
        "status": "attached",
        "attached_from": str(source),
        "config_fingerprint": config_fingerprint,
    }
    for key, value in defaults.items():
        if key not in payload or payload[key] in (None, ""):
            payload[key] = value
            changed = True
    if changed:
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def attach_run_results(
    project_path: str | Path,
    results_path: str | Path,
    *,
    run_id: str | None = None,
    overwrite: bool = False,
) -> list[AttachedRun]:
    """Copy run results into the project's ``runs/`` and set the latest run.

    The source is never deleted. An existing target run is replaced only if
    ``overwrite`` is true. ``run_id`` renames the run when a single one is found;
    it must be a plain folder name.
    """

    project_dir = Path(project_path)
    if not (project_dir / "project.yaml").is_file():
        raise FileNotFoundError(f"Not a complete .ofcd project: {project_dir}")

    source_runs = discover_result_runs(results_path, run_id=run_id)
    store = FileSessionStore.open(project_dir)
    attached: list[AttachedRun] = []
    try:
        fingerprint = store.config_fingerprint()
        for source_run in source_runs:
            target_run_id = validate_run_id(
                run_id if run_id and len(source_runs) == 1 else source_run.name
            )
            destination = project_dir / "runs" / target_run_id
            if source_run.resolve() != destination.resolve():
                _copy_run_dir(source_run, destination, overwrite=overwrite)
            _ensure_manifest(
                destination,
                run_id=target_run_id,
                source=source_run,
                config_fingerprint=fingerprint,
            )
            result_path = destination / "results.h5"
            attached.append(
                AttachedRun(
                    run_id=target_run_id,
                    source=source_run,
                    destination=destination,
                    result_size_bytes=result_path.stat().st_size,
                )
            )
        if attached:
            store.last_run_id = attached[-1].run_id
            store.save()
        return attached
    finally:
        store.close()
