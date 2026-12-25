"""Implementation of the ``openfcd benchmark`` command."""

from __future__ import annotations

import json
from pathlib import Path


def benchmark_workers_cmd(
    project_path: Path,
    frames: str | None,
    sample_frames: int,
    max_workers: int,
    json_output: bool,
) -> None:
    """Benchmark CPU worker counts on project frames and print the saved profile."""
    from openfcd.performance import benchmark_project_workers

    payload, path = benchmark_project_workers(
        project_path,
        frames_filter=frames,
        sample_frames=sample_frames,
        max_workers=max_workers if max_workers > 0 else None,
    )
    result = {
        "profile": str(path),
        "selected_workers": payload["selected_workers"],
        "sample_frames": payload["sample_frames"],
        "candidates": payload["candidates"],
        "strict_exactness": payload["strict_exactness"],
    }
    if json_output:
        print(json.dumps(result, sort_keys=True))
        return
    print(f"Worker profile: {path}")
    print(f"Selected workers: {result['selected_workers']} (results identical to a serial run)")
    for row in result["candidates"]:
        status = "exact" if row["exact_to_serial"] else f"rejected: {row['mismatch']}"
        print(
            f"  workers={row['workers']}: {row['elapsed_seconds']:.3f}s "
            f"({row['seconds_per_frame']:.3f}s/frame), {status}"
        )
