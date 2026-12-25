"""Batch statistics stored for a run: mean, median, RMS and frame count."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io import result as result_module
from openfcd.io.annotation import PolygonData
from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.aggregate import EtaAccumulator
from tests.checkerboard_project import write_checkerboard_project


def _frames_with_gaps() -> np.ndarray:
    rng = np.random.default_rng(3)
    frames = rng.normal(size=(7, 37, 53))
    frames[rng.random(frames.shape) < 0.3] = np.nan
    frames[:, :5, :5] = np.nan  # never measured
    frames[1:, 6, 6] = np.nan  # measured once
    frames[0, 6, 6] = 2.0
    return frames


@pytest.mark.parametrize("n_frames", [3, 60])
def test_run_stores_statistics_of_its_frames(tmp_path: Path, n_frames: int) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=n_frames, shape=(64, 64))
    args = ["run", str(project_dir), "--run-id", "r", "--workers", "2"]
    outcome = CliRunner().invoke(app, [*args, "--hdf5-storage-dtype", "float64"])
    assert outcome.exit_code == 0, outcome.output

    with HDF5ResultStore.open(project_dir / "runs/r/results.h5", "r") as store:
        frames = np.stack([store.read_frame("default", i) for i in store.list_frames("default")])
        summary = {
            name: store.read_summary("default", name)
            for name in ("eta_mean", "eta_median", "eta_rms")
        }
        meta = store.read_batch_meta("default")

    assert len(frames) == n_frames
    assert meta["n_frames"] == n_frames
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        np.testing.assert_allclose(summary["eta_mean"], np.nanmean(frames, axis=0), atol=1e-12)
        np.testing.assert_array_equal(summary["eta_median"], np.nanmedian(frames, axis=0))
        rms = np.sqrt(np.nanmean(frames**2, axis=0))
        np.testing.assert_allclose(summary["eta_rms"], rms, atol=1e-12)


def test_run_with_masked_body_gives_no_numpy_warnings(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    store = FileSessionStore.open(project_dir)
    outline = [[50, 60], [50, 90], [70, 90], [70, 60]]
    store.annotation.polygons = [PolygonData(vertices=outline, label="body")]
    store.save()

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        outcome = CliRunner().invoke(app, ["run", str(project_dir), "--run-id", "r"])
    assert outcome.exit_code == 0, outcome.output

    with HDF5ResultStore.open(project_dir / "runs/r/results.h5", "r") as results:
        for name in ("eta_mean", "eta_median", "eta_rms"):
            assert np.isnan(results.read_summary("default", name)[60, 75])


@pytest.mark.parametrize("compression", [None, "gzip"])
@pytest.mark.parametrize("block_bytes", [1, 5000, 128 * 1024**2])
def test_median_does_not_depend_on_the_block_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, block_bytes: int, compression: str | None
) -> None:
    monkeypatch.setattr(result_module, "_MEDIAN_BLOCK_BYTES", block_bytes)
    frames = _frames_with_gaps()
    with HDF5ResultStore.open(tmp_path / "r.h5", "w", compression=compression) as store:
        for i, frame in enumerate(frames):
            store.write_frame("default", i, frame, {"status": "ok"})
        store.write_frame("default", len(frames), np.zeros((1, 1)), {"status": "error"})
        median = store.frame_median("default", frames.shape[1:])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        np.testing.assert_array_equal(median, np.nanmedian(frames, axis=0))


def test_accumulator_ignores_missing_samples_and_other_shapes() -> None:
    frames = _frames_with_gaps()
    accumulator = EtaAccumulator()
    for frame in frames:
        accumulator.update(frame)
    accumulator.update(np.zeros((1, 1)))

    mean, rms = accumulator.mean_and_rms()
    assert accumulator.n_frames == len(frames)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        np.testing.assert_allclose(mean, np.nanmean(frames, axis=0), atol=1e-12)
        np.testing.assert_allclose(rms, np.sqrt(np.nanmean(frames**2, axis=0)), atol=1e-12)
