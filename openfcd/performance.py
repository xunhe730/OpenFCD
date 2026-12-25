"""Measure the fastest frame concurrency that reproduces serial results exactly.

The best worker count depends on machine and data, so it is measured with
``compute_frame``. A candidate is accepted only if its output, including NaN
positions and QC maps, is element-wise identical to a serial run.

Profiles are stored in the project and apply only to the same machine, compute
fingerprint and reference array. They are performance hints, never scientific
inputs.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import numpy as np

if TYPE_CHECKING:
    from openfcd.io.annotation import AnnotationSchema
    from openfcd.io.project import ProjectModel
    from openfcd.pipeline.frame import FrameInputsSnapshot, FrameResult


PROFILE_SCHEMA_VERSION = 1
_PROFILE_DIR = "performance"


def current_machine_descriptor() -> dict[str, Any]:
    """Return the host properties that identify a profile, including the hostname."""
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count() or 1,
    }


def current_machine_id() -> str:
    """Return a 16-character hash of :func:`current_machine_descriptor`."""
    payload = json.dumps(current_machine_descriptor(), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def array_sha256(array: np.ndarray) -> str:
    """Hash the dtype, shape and C-order bytes of an array."""
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("ascii"))
    digest.update(json.dumps(list(arr.shape)).encode("ascii"))
    digest.update(memoryview(arr).cast("B"))
    return digest.hexdigest()


def source_signature(
    project: ProjectModel,
    annotation: AnnotationSchema | None,
    reference: np.ndarray,
    project_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return the input fingerprint that a worker profile must match to be used."""
    from openfcd.io.fingerprint import compute_fingerprint

    return {
        "compute_fingerprint": compute_fingerprint(project, annotation, project_dir),
        "reference_sha256": array_sha256(reference),
        "reference_shape": list(reference.shape),
        "reference_dtype": str(reference.dtype),
    }


def profile_path(project_dir: str | Path, machine_id: str | None = None) -> Path:
    machine = machine_id or current_machine_id()
    return Path(project_dir) / _PROFILE_DIR / f"cpu-worker-{machine}.json"


def benchmark_progress_path(project_dir: str | Path, machine_id: str | None = None) -> Path:
    """Return the path of the status file updated during a benchmark."""
    machine = machine_id or current_machine_id()
    return Path(project_dir) / _PROFILE_DIR / f"cpu-worker-{machine}.progress.json"


def _write_benchmark_progress(project_dir: str | Path, payload: dict[str, Any]) -> None:
    """Atomically write the benchmark status file, ignoring write errors."""
    path = benchmark_progress_path(project_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)
    except OSError:
        # The status file is optional; an unwritable volume must not abort.
        return


def load_verified_worker_profile(
    project_dir: str | Path,
    signature: dict[str, Any],
) -> dict[str, Any] | None:
    """Return this machine's profile, or None if missing, invalid or outdated.

    ``signature`` is the current :func:`source_signature`.
    """
    path = profile_path(project_dir)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != PROFILE_SCHEMA_VERSION:
        return None
    if payload.get("machine_id") != current_machine_id():
        return None
    if payload.get("source_signature") != signature:
        return None
    selected = payload.get("selected_workers")
    if not isinstance(selected, int) or selected < 1:
        return None
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return None
    if not any(
        isinstance(row, dict) and row.get("workers") == selected and row.get("exact_to_serial")
        for row in candidates
    ):
        return None
    return payload


def write_worker_profile(project_dir: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write the profile of the current machine and return its path."""
    path = profile_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def benchmark_worker_candidates(max_workers: int, frame_count: int) -> list[int]:
    """Return the worker counts to measure, up to ``max_workers``.

    Includes powers of two, even counts from 6 to 12 (the optimum often lies
    between powers of two) and steps of 4 from 16, which limits the run time on
    many-core hosts.
    """
    upper = max(1, min(int(max_workers), max(1, frame_count)))
    result = {1, upper}
    power = 2
    while power < upper:
        result.add(power)
        power *= 2
    for workers in range(6, min(upper, 12) + 1, 2):
        result.add(workers)
    for workers in range(16, upper, 4):
        result.add(workers)
    return sorted(result)


def default_benchmark_max_workers(frame_count: int) -> int:
    """Return the default sweep ceiling: logical CPUs, limited by ``frame_count``.

    This is not a run default. Lower it when the machine is short on memory.
    """
    return max(1, min(os.cpu_count() or 1, max(1, frame_count)))


def _result_equal(serial: FrameResult, candidate: FrameResult) -> tuple[bool, str | None]:
    """Return whether two results are identical and, if not, what differs."""
    if serial.eta_mm.shape != candidate.eta_mm.shape:
        return False, "eta_shape"
    if serial.eta_mm.dtype != candidate.eta_mm.dtype:
        return False, "eta_dtype"
    if not np.array_equal(serial.eta_mm, candidate.eta_mm, equal_nan=True):
        return False, "eta_values"
    left_qc = serial.qc_datasets or {}
    right_qc = candidate.qc_datasets or {}
    if set(left_qc) != set(right_qc):
        return False, "qc_keys"
    for name in sorted(left_qc):
        lhs, rhs = left_qc[name], right_qc[name]
        if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
            return False, f"qc_{name}_layout"
        if not np.array_equal(lhs, rhs, equal_nan=True):
            return False, f"qc_{name}_values"
    if serial.diagnostics != candidate.diagnostics:
        return False, "diagnostics"
    return True, None


def _sample_positions(frame_count: int, sample_frames: int) -> list[int]:
    if frame_count < 1:
        raise ValueError("No frames available for CPU worker benchmark")
    count = min(max(1, int(sample_frames)), frame_count)
    if count == 1:
        return [0]
    return sorted({round(i * (frame_count - 1) / (count - 1)) for i in range(count)})


def _compute_results(
    snapshot: FrameInputsSnapshot,
    frame_paths: list[Path],
    workers: int,
    on_complete: Callable[[], None] | None = None,
) -> list[FrameResult]:
    from openfcd.pipeline.frame import build_frame_inputs, compute_frame

    def one(path: Path):
        return compute_frame(build_frame_inputs(snapshot, path, fast_preview=False))

    if workers == 1:
        results = []
        for path in frame_paths:
            results.append(one(path))
            if on_complete is not None:
                on_complete()
        return results
    # As in ComputeStage, workers share the immutable prepared reference and only
    # result collection is ordered. No HDF5 output is written.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfcd-bench") as pool:
        futures = {pool.submit(one, path): index for index, path in enumerate(frame_paths)}
        results: list[FrameResult | None] = [None] * len(frame_paths)
        for future in as_completed(futures):
            results[futures[future]] = future.result()
            if on_complete is not None:
                on_complete()
    return [result for result in results if result is not None]


def benchmark_project_workers(
    project_dir: str | Path,
    *,
    frames_filter: str | None = None,
    sample_frames: int = 4,
    max_workers: int | None = None,
) -> tuple[dict[str, Any], Path]:
    """Benchmark worker counts on sampled frames and save the fastest exact one.

    ``max_workers`` defaults to the logical CPU count. More than
    ``sample_frames`` frames are used if needed to keep that many workers busy.
    Candidates that differ from the serial run stay in the report but are never
    selected. Returns the profile and its path.
    """
    from openfcd.io.image import scan_frames
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.frame import FrameInputsSnapshot, prepare_reference_precompute
    from openfcd.pipeline.stages.preprocess import _filter_frames

    project_path = Path(project_dir)
    store = FileSessionStore.open(project_path, read_only=True)
    try:
        project = store.project
        annotation = store.annotation
        all_frames = scan_frames(project.data.frames_dir, project.data.pattern)
        if frames_filter:
            all_frames = _filter_frames(all_frames, frames_filter)
        # Resolve the sweep ceiling before selecting samples: a worker count
        # cannot be measured with fewer frames in flight than workers.
        upper = (
            default_benchmark_max_workers(len(all_frames))
            if max_workers is None or max_workers <= 0
            else max_workers
        )
        requested_samples = max(int(sample_frames), min(int(upper), len(all_frames)))
        positions = _sample_positions(len(all_frames), requested_samples)
        sample_paths = [all_frames[index] for index in positions]

        # Use the same reference image as a normal run.
        from openfcd.pipeline.inputs import build_geom_params, resolve_reference

        reference = resolve_reference(project, project_path)
        snapshot = FrameInputsSnapshot.from_session(
            annotation, project, build_geom_params(project), reference, project_path
        )
        snapshot = prepare_reference_precompute(snapshot, fast_preview=False)
        signature = source_signature(project, annotation, reference, project_path)

        candidates = benchmark_worker_candidates(upper, len(sample_paths))
        if 1 not in candidates:
            candidates.insert(0, 1)

        started = time.perf_counter()

        def publish(
            status: str,
            completed: int,
            current_workers: int | None,
            candidate_frames_completed: int | None = None,
        ) -> None:
            elapsed = time.perf_counter() - started
            _write_benchmark_progress(
                project_path,
                {
                    "schema_version": PROFILE_SCHEMA_VERSION,
                    "kind": "cpu_worker_benchmark",
                    "status": status,
                    "machine_id": current_machine_id(),
                    "frames_total": len(sample_paths),
                    "sample_frames": [path.name for path in sample_paths],
                    "candidate_workers": candidates,
                    "candidates_completed": completed,
                    "current_workers": current_workers,
                    "candidate_frames_completed": candidate_frames_completed,
                    "candidate_frames_total": (
                        len(sample_paths) if current_workers is not None else None
                    ),
                    "elapsed_seconds": round(elapsed, 3),
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )

        publish("running", 0, 1)
        serial_started = time.perf_counter()
        serial_done = 0

        def serial_progress() -> None:
            nonlocal serial_done
            serial_done += 1
            publish("running", 0, 1, serial_done)

        serial_results = _compute_results(snapshot, sample_paths, 1, serial_progress)
        serial_elapsed = time.perf_counter() - serial_started
        rows: list[dict[str, Any]] = [
            {
                "workers": 1,
                "elapsed_seconds": round(serial_elapsed, 6),
                "seconds_per_frame": round(serial_elapsed / len(sample_paths), 6),
                "exact_to_serial": True,
                "mismatch": None,
            }
        ]
        publish("running", 1, None)

        for candidate_index, workers in enumerate(candidates):
            if workers == 1:
                continue
            candidate_done = 0

            def candidate_progress() -> None:
                nonlocal candidate_done
                candidate_done += 1
                publish("running", candidate_index, workers, candidate_done)

            publish("running", candidate_index, workers, 0)
            candidate_started = time.perf_counter()
            candidate_results = _compute_results(
                snapshot, sample_paths, workers, candidate_progress
            )
            elapsed = time.perf_counter() - candidate_started
            mismatch: str | None = None
            exact = len(serial_results) == len(candidate_results)
            if exact:
                for baseline, candidate in zip(serial_results, candidate_results):
                    exact, mismatch = _result_equal(baseline, candidate)
                    if not exact:
                        break
            else:
                mismatch = "result_count"
            rows.append(
                {
                    "workers": workers,
                    "elapsed_seconds": round(elapsed, 6),
                    "seconds_per_frame": round(elapsed / len(sample_paths), 6),
                    "exact_to_serial": bool(exact),
                    "mismatch": mismatch,
                }
            )
            publish("running", candidate_index + 1, None)

        viable = [row for row in rows if row["exact_to_serial"]]
        selected = min(viable, key=lambda row: (row["elapsed_seconds"], row["workers"]))
        payload = {
            "schema_version": PROFILE_SCHEMA_VERSION,
            "profile_id": str(uuid4()),
            "created_at": datetime.now(UTC).isoformat(),
            "machine_id": current_machine_id(),
            "machine": current_machine_descriptor(),
            "execution_backend": "cpu_thread_pool",
            "reference_precompute": snapshot.reference_precompute is not None,
            "source_signature": signature,
            "frames_filter": frames_filter,
            "sample_positions": positions,
            "sample_frames": [path.name for path in sample_paths],
            "sample_sha256": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sample_paths
            },
            "candidates": rows,
            "selected_workers": int(selected["workers"]),
            "total_elapsed_seconds": round(time.perf_counter() - started, 6),
            "strict_exactness": "eta + all QC arrays + diagnostics vs serial",
        }
        path = write_worker_profile(project_path, payload)
        publish("complete", len(candidates), None)
        return payload, path
    finally:
        store.close()
