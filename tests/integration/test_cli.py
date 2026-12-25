"""Integration tests for the openfcd CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.project import ProjectModel
from tests.checkerboard_project import write_checkerboard_project

runner = CliRunner()


def _write_minimal_project(dir_path: Path, name: str = "test-project") -> Path:
    """Create a minimal valid project.yaml in dir_path."""
    import io

    from ruamel.yaml import YAML

    data = {
        "name": name,
        "created": "2026-04-22T10:00:00+00:00",
        "format_version": 0,
        "geometry": {
            "pattern_period_mm": 1.2,
            "optical_stack": {"preset": "custom", "layers": []},
        },
        "data": {
            "frames_dir": str(dir_path / "images"),
            "pattern": "Img*.jpg",
        },
        "process": {
            "flatfield_sigma": 300.0,
            "detrend": "plane",
            "taper": {"kind": "tukey", "alpha": 0.08},
            "edge_nan_mm": 3.0,
        },
        "viz": {
            "eta_vmin_mm": -0.35,
            "eta_vmax_mm": 0.35,
            "cmap": "RdBu_r",
            "figure_dpi": 200,
        },
    }
    yaml = YAML()
    yaml.default_flow_style = False
    buf = io.StringIO()
    yaml.dump(data, buf)
    (dir_path / "project.yaml").write_text(buf.getvalue())
    return dir_path / "project.yaml"


def _write_invalid_project(dir_path: Path) -> Path:
    """Create an invalid project.yaml (missing required fields)."""
    content = "name: broken\n"  # missing created, geometry, data
    (dir_path / "project.yaml").write_text(content)
    return dir_path / "project.yaml"


# Test 1: version


def test_version() -> None:
    """`openfcd version` prints the package __version__."""
    import openfcd

    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert openfcd.__version__ in result.output


# Test 2: validate valid project


def test_validate_valid(tmp_path: Path) -> None:
    """`openfcd validate` exits 0 for a valid project."""
    _write_minimal_project(tmp_path)
    result = runner.invoke(app, ["validate", str(tmp_path)])
    assert result.exit_code == 0
    assert "valid" in result.output.lower()


# Test 3: validate invalid project


def test_validate_invalid(tmp_path: Path) -> None:
    """`openfcd validate` exits 2 for an invalid project."""
    _write_invalid_project(tmp_path)
    result = runner.invoke(app, ["validate", str(tmp_path)])
    assert result.exit_code == 2


# Test 4: project info


def test_project_info(tmp_path: Path) -> None:
    """`openfcd project info` prints project name."""
    _write_minimal_project(tmp_path, name="my-cool-project")
    result = runner.invoke(app, ["project", "info", str(tmp_path)])
    assert result.exit_code == 0
    assert "my-cool-project" in result.output


def test_replay_figure_writes_png(tmp_path: Path) -> None:
    """`openfcd replay --figure` renders a registered figure."""
    import numpy as np

    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "replay.ofcd"
    store = FileSessionStore.new(project_dir, "replay")
    store.record_run("run-test", {})
    store.close()
    run_dir = project_dir / "runs" / "run-test"
    results = HDF5ResultStore.open(run_dir / "results.h5", "w")
    results.write_frame("default", 0, np.ones((8, 8)), {"status": "ok"})
    results.close()

    out = tmp_path / "eta.png"
    result = runner.invoke(
        app,
        [
            "replay",
            str(project_dir),
            "--run",
            "run-test",
            "--figure",
            "eta_heatmap",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert out.stat().st_size > 0


def test_profile_replay_context_is_run_safe_and_deterministic(tmp_path: Path) -> None:
    import numpy as np

    from openfcd.cli.cmd_replay import _profile_replay_context
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.scene import ProfileLine, SceneSpec, SceneType
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "profile-replay.ofcd"
    store = FileSessionStore.new(project_dir, "profile-replay")
    store.record_run("run-other", {})
    store.record_run("run-test", {})
    store.add_scene(
        SceneSpec(
            id="wrong",
            name="wrong run",
            type=SceneType.PROFILE,
            frame_indices=[0],
            run_id="run-other",
            profile_lines={0: ProfileLine(p0=(2.0, 0.0), p1=(2.0, 7.0))},
        )
    )
    store.add_scene(
        SceneSpec(
            id="right",
            name="right run",
            type=SceneType.PROFILE,
            frame_indices=[1, 2],
            run_id="run-test",
            viz_params={"frame_idx": 2},
            profile_lines={
                1: ProfileLine(p0=(3.0, 0.0), p1=(3.0, 7.0)),
                2: ProfileLine(p0=(4.0, 0.0), p1=(4.0, 7.0)),
            },
        )
    )
    store.save()
    store.close()
    run_dir = project_dir / "runs" / "run-test"
    results = HDF5ResultStore.open(run_dir / "results.h5", "w")
    results.write_frame(
        "default", 1, np.ones((8, 8)), {"status": "ok", "frame_path": "Img000001.png"}
    )
    results.write_frame(
        "default",
        2,
        np.ones((8, 8)) * 2,
        {
            "status": "ok",
            "frame_path": "Img000002.png",
            "pixel_per_mm": 8.0,
            "spatial_calibration_source": "carrier_detected",
        },
    )
    results.close()

    reopened = FileSessionStore.open(project_dir, read_only=True)
    result_store = HDF5ResultStore.open(run_dir / "results.h5", "r")
    try:
        ctx = _profile_replay_context(reopened, result_store, "run-test")
    finally:
        result_store.close()
        reopened.close()

    assert ctx.run_id == "run-test"
    assert ctx.batch == "default"
    assert ctx.frame_idx == 2
    assert ctx.profile_line == ((4.0, 0.0), (4.0, 7.0))
    assert ctx.px_per_mm == 8.0
    assert ctx.spatial_calibration_source == "carrier_detected"


def test_profile_replay_context_empty_when_no_eligible_scene(tmp_path: Path) -> None:
    import numpy as np

    from openfcd.cli.cmd_replay import _profile_replay_context
    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "profile-replay-empty.ofcd"
    store = FileSessionStore.new(project_dir, "profile-replay-empty")
    store.record_run("run-test", {})
    store.save()
    store.close()
    run_dir = project_dir / "runs" / "run-test"
    results = HDF5ResultStore.open(run_dir / "results.h5", "w")
    results.write_batch("default", {"eta_mean": np.ones((4, 4))}, {"status": "ok"})
    results.close()

    reopened = FileSessionStore.open(project_dir, read_only=True)
    result_store = HDF5ResultStore.open(run_dir / "results.h5", "r")
    try:
        ctx = _profile_replay_context(reopened, result_store, "run-test")
    finally:
        result_store.close()
        reopened.close()

    assert ctx.eta is None
    assert ctx.profile_line is None
    assert ctx.degraded_reason


def test_run_manifest_uses_frame_calibrations(tmp_path: Path) -> None:
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.summaries import build_run_manifest

    project_dir = tmp_path / "manifest.ofcd"
    store = FileSessionStore.new(project_dir, "manifest")
    try:
        manifest = build_run_manifest(
            store.project,
            "run-test",
            None,
            2,
            "success",
            {
                "frame_calibrations": [
                    {
                        "pixel_per_mm": 7.0,
                        "pattern_period_mm": 1.2,
                        "alpha": 0.25,
                        "h_p_eff_mm": 14.0,
                        "eta_unit": "mm",
                        "spatial_calibration_source": "carrier_detected",
                    },
                    {
                        "pixel_per_mm": 9.0,
                        "pattern_period_mm": 1.2,
                        "alpha": 0.25,
                        "h_p_eff_mm": 14.0,
                        "eta_unit": "mm",
                        "spatial_calibration_source": "carrier_detected",
                    },
                ]
            },
        )
    finally:
        store.close()

    assert manifest["calibration_status"] == "ok"
    assert manifest["pixel_per_mm_median"] == 8.0
    assert manifest["calibration"]["n_calibrated_frames"] == 2


def test_run_manifest_missing_calibration_does_not_fake_median(tmp_path: Path) -> None:
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.summaries import build_run_manifest

    project_dir = tmp_path / "manifest-missing.ofcd"
    store = FileSessionStore.new(project_dir, "manifest-missing")
    try:
        manifest = build_run_manifest(store.project, "run-test", None, 2, "error", {})
    finally:
        store.close()

    assert manifest["calibration_status"] == "missing"
    assert "pixel_per_mm_median" not in manifest


def test_batch_calibration_meta_uses_successful_frames_only() -> None:
    from openfcd.pipeline.summaries import _batch_calibration_meta

    meta = _batch_calibration_meta(
        [
            {
                "pixel_per_mm": 6.0,
                "pattern_period_mm": 1.2,
                "alpha": 0.25,
                "h_p_eff_mm": 14.0,
                "eta_unit": "mm",
                "spatial_calibration_source": "carrier_detected",
            },
            {
                "pixel_per_mm": 10.0,
                "pattern_period_mm": 1.2,
                "alpha": 0.25,
                "h_p_eff_mm": 14.0,
                "eta_unit": "mm",
                "spatial_calibration_source": "carrier_detected",
            },
        ]
    )

    assert meta["pixel_per_mm_median"] == 8.0
    assert meta["pixel_per_mm_min"] == 6.0
    assert meta["pixel_per_mm_max"] == 10.0
    assert json.loads(meta["calibration_json"])["n_calibrated_frames"] == 2


def test_compute_stage_writes_frame_calibration_attrs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.frame import FrameResult
    from openfcd.pipeline.stages import ComputeStage

    project_dir = tmp_path / "compute-stage.ofcd"
    store = FileSessionStore.new(project_dir, "compute-stage")
    project = store.project
    (project_dir / "runs" / "run-test").mkdir(parents=True)
    result_store = HDF5ResultStore.open(project_dir / "runs" / "run-test" / "results.h5", "w")

    _calibration = {
        "pixel_per_mm": 8.0,
        "pattern_period_mm": 1.2,
        "checker_cell_mm": 1.2,
        "checker_cell_semantics": "single checker cell side length, not full black-white cycle",
        "alpha": 0.25,
        "h_p_eff_mm": 14.0,
        "eta_unit": "mm",
        "spatial_calibration_source": "carrier_detected",
    }
    _qc_attrs = {
        "saturated_ratio": 0.0,
        "invalid_ratio": 0.0,
        "carrier_amp_median": 3.0,
        "poisson_residual_rms": 0.0,
        "curl_inconsistency_rms": 0.0,
        "phase_residual_rms": 0.0,
        "slope_rms": 0.0,
    }

    def fake_compute_frame(inputs, *, progress_cb=None, cancel=None):
        eta = np.ones(inputs.ref_shape, dtype=np.float64)
        qc = {
            "carrier_amplitude": np.full(inputs.ref_shape, 3.0),
            "valid_mask": np.ones(inputs.ref_shape, dtype=bool),
            "artifact_mask": np.zeros(inputs.ref_shape, dtype=bool),
            "phase_residual": np.zeros(inputs.ref_shape),
            "poisson_residual": np.zeros(inputs.ref_shape),
            "poisson_residual_x": np.zeros(inputs.ref_shape),
            "poisson_residual_y": np.zeros(inputs.ref_shape),
            "curl_inconsistency": np.zeros(inputs.ref_shape),
        }
        return FrameResult(
            eta_mm=eta,
            qc_datasets=qc,
            diagnostics={
                "pixel_per_mm": 8.0,
                "calibration": _calibration,
                "qc_attrs": _qc_attrs,
            },
        )

    monkeypatch.setattr("openfcd.pipeline.frame.compute_frame", fake_compute_frame)

    # Use a real tiny image so load_gray succeeds via build_frame_inputs
    img_path = tmp_path / "Img000001.png"
    from skimage.io import imsave

    imsave(str(img_path), np.ones((4, 4), dtype=np.uint8) * 128)

    from openfcd.pipeline.compute import GeomParams

    geom = GeomParams(pattern_period_mm=1.2, alpha=0.25, h_p_eff_mm=14.0)

    ctx = {
        "run_id": "run-test",
        "frame_paths": [img_path],
        "frame_count": 1,
        "reference_image": np.ones((4, 4), dtype=np.float64),
        "geom_params": geom,
        "result_store": result_store,
        "project": project,
        "annotation": None,
    }

    try:
        list(ComputeStage().run(ctx))
        attrs = result_store.read_frame_attrs("default", 0)
        qc_names = result_store.list_frame_qc("default", 0)
        carrier_amp = result_store.read_frame_qc("default", 0, "carrier_amplitude")
    finally:
        result_store.close()
        store.close()

    assert attrs["pixel_per_mm"] == 8.0
    assert attrs["eta_unit"] == "mm"
    assert attrs["checker_cell_mm"] == 1.2
    assert (
        attrs["checker_cell_semantics"]
        == "single checker cell side length, not full black-white cycle"
    )
    assert attrs["carrier_amp_median"] == 3.0
    assert attrs["poisson_residual_rms"] == 0.0
    assert attrs["curl_inconsistency_rms"] == 0.0
    assert attrs["qc_verdict"] == "PASS"
    assert "carrier_amplitude" in qc_names
    assert "poisson_residual_x" in qc_names
    assert "poisson_residual_y" in qc_names
    np.testing.assert_allclose(carrier_amp, np.full((4, 4), 3.0))
    assert ctx["frame_calibrations"][0]["pixel_per_mm"] == 8.0


def test_qc_cli_commands_write_reports(tmp_path: Path) -> None:
    import numpy as np

    from openfcd.io.result import HDF5ResultStore
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "qc.ofcd"
    store = FileSessionStore.new(project_dir, "qc")
    store.record_run("run-test", {})
    store.close()
    run_dir = project_dir / "runs" / "run-test"
    qc = {
        "valid_mask": np.ones((8, 8), dtype=bool),
        "carrier_amplitude": np.ones((8, 8)) * 2.0,
        "phase_residual": np.zeros((8, 8)),
        "poisson_residual": np.zeros((8, 8)),
        "curl_inconsistency": np.zeros((8, 8)),
    }
    results = HDF5ResultStore.open(run_dir / "results.h5", "w")
    results.write_frame(
        "default",
        0,
        np.ones((8, 8)) * 0.1,
        {
            "status": "ok",
            "qc_verdict": "PASS",
            "invalid_ratio": 0.0,
            "checker_cell_mm": 1.2,
            "pixel_per_mm": 8.0,
            "h_p_eff_mm": 12.0,
            "alpha": 0.25,
        },
        qc_datasets=qc,
    )
    results.close()

    qc_png = tmp_path / "qc.png"
    result = runner.invoke(
        app,
        [
            "qc-summary",
            str(project_dir),
            "--run",
            "run-test",
            "--frame",
            "0",
            "--output",
            str(qc_png),
        ],
    )
    assert result.exit_code == 0, result.output
    assert qc_png.exists()
    assert qc_png.stat().st_size > 0

    noise_json = tmp_path / "noise.json"
    result = runner.invoke(
        app,
        ["noise-floor", str(project_dir), "--from-run", "run-test", "--output", str(noise_json)],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(noise_json.read_text())["valid_frame_count"] == 1

    sens_json = tmp_path / "sensitivity.json"
    result = runner.invoke(
        app,
        [
            "sensitivity",
            str(project_dir),
            "--run",
            "run-test",
            "--frame",
            "0",
            "--output",
            str(sens_json),
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(sens_json.read_text())
    assert report["frame_id"] == 0
    assert report["perturbations"]


# Test 5: run --json produces valid JSON lines


def test_run_json(tmp_path: Path) -> None:
    """`openfcd run --json` computes the frames and prints one JSON object per event."""
    project_dir = write_checkerboard_project(tmp_path, n_frames=2)

    result = runner.invoke(app, ["run", str(project_dir), "--workers", "1", "--json"])

    assert result.exit_code == 0, result.output
    events = [json.loads(line) for line in result.output.splitlines() if line.strip()]
    required_fields = {
        "kind",
        "stage",
        "batch",
        "frame_idx",
        "substage",
        "progress",
        "total",
        "completed",
        "metrics",
        "run_id",
        "seq",
        "timestamp",
    }
    for event in events:
        assert required_fields <= set(event), f"Missing fields in: {event}"
    assert {event["stage"] for event in events} == {"preprocess", "compute", "postprocess"}
    run_id = events[-1]["run_id"]
    assert run_id.startswith("run-")
    assert (project_dir / "runs" / run_id / "results.h5").is_file()


# Test 6: project runs with STALE/OK markers


def test_project_runs_stale(tmp_path: Path) -> None:
    """`openfcd project runs` lists runs with STALE/OK markers."""
    _write_minimal_project(tmp_path)

    # Create a fake run with a manifest
    from openfcd.io.store import FileSessionStore

    store = FileSessionStore.open(tmp_path)
    run_id = "run-20260422-100000"
    manifest = {
        "project_name": "test-project",
        "run_id": run_id,
        "config_fingerprint": store.config_fingerprint(),  # same = not stale
        "status": "success",
    }
    store.record_run(run_id, manifest)
    store.close()

    result = runner.invoke(app, ["project", "runs", str(tmp_path)])
    assert result.exit_code == 0
    assert run_id in result.output
    assert "OK" in result.output


def test_auto_mask_cli_fake_backend_writes_annotation_and_report(tmp_path: Path) -> None:
    import json

    import numpy as np
    from skimage.io import imsave

    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.io.annotation import load as load_annotation
    from openfcd.io.annotation import save as save_annotation
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "auto-cli.ofcd"
    store = FileSessionStore.new(project_dir, "auto-cli")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(2):
        imsave(str(frames_dir / f"Img{idx:06d}.png"), (np.ones((16, 16)) * 120).astype(np.uint8))
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "Img*.png"
    store.save()
    store.close()
    save_annotation(
        project_dir / "annotations" / "default.json",
        AnnotationSchema(
            frame_polygons={
                "Img000000.png": [
                    PolygonData(vertices=[[2.0, 2.0], [2.0, 5.0], [5.0, 5.0]], label="body")
                ]
            }
        ),
    )

    result = runner.invoke(
        app,
        [
            "auto-mask",
            str(project_dir),
            "--backend",
            "fake",
            "--fit-mode",
            "box",
            "--overwrite",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["frames_total"] == 2
    assert payload["fit_mode"] == "box"
    ann = load_annotation(project_dir / "annotations" / "default.json")
    assert "Img000001.png" in ann.frame_polygons
    assert all(len(polys[0].vertices) == 4 for polys in ann.frame_polygons.values())
    assert (project_dir / "annotations" / "auto_mask_report.json").exists()


def test_auto_mask_review_cli_writes_png(tmp_path: Path) -> None:
    import json

    import numpy as np
    from skimage.io import imsave

    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.io.annotation import save as save_annotation
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "auto-review.ofcd"
    store = FileSessionStore.new(project_dir, "auto-review")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(2):
        imsave(str(frames_dir / f"Img{idx:06d}.png"), (np.ones((16, 16)) * 120).astype(np.uint8))
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "Img*.png"
    store.save()
    store.close()
    save_annotation(
        project_dir / "annotations" / "default.json",
        AnnotationSchema(
            frame_polygons={
                "Img000000.png": [
                    PolygonData(vertices=[[2.0, 2.0], [2.0, 5.0], [5.0, 5.0]], label="body")
                ]
            }
        ),
    )
    result = runner.invoke(app, ["auto-mask", str(project_dir), "--backend", "fake", "--json"])
    assert result.exit_code == 0, result.output

    output = tmp_path / "review.png"
    result = runner.invoke(
        app, ["auto-mask-review", str(project_dir), "--output", str(output), "--json"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["frames_rendered"] == 2
    assert output.exists()
    assert output.stat().st_size > 0


def test_auto_mask_confirm_cli_updates_report(tmp_path: Path) -> None:
    import json

    import numpy as np
    from skimage.io import imsave

    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.io.annotation import save as save_annotation
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "auto-confirm.ofcd"
    store = FileSessionStore.new(project_dir, "auto-confirm")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(2):
        imsave(str(frames_dir / f"Img{idx:06d}.png"), (np.ones((16, 16)) * 120).astype(np.uint8))
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "Img*.png"
    store.save()
    store.close()
    save_annotation(
        project_dir / "annotations" / "default.json",
        AnnotationSchema(
            frame_polygons={
                "Img000000.png": [
                    PolygonData(vertices=[[2.0, 2.0], [2.0, 5.0], [5.0, 5.0]], label="body")
                ]
            }
        ),
    )
    result = runner.invoke(app, ["auto-mask", str(project_dir), "--backend", "fake", "--json"])
    assert result.exit_code == 0, result.output
    report_path = project_dir / "annotations" / "auto_mask_report.json"
    report = json.loads(report_path.read_text())
    report["frames"][1]["needs_review"] = True
    report["needs_review_count"] = 1
    report_path.write_text(json.dumps(report), encoding="utf-8")

    result = runner.invoke(app, ["auto-mask-confirm", str(project_dir), "Img000001.png", "--json"])

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["confirmed"] is True
    assert payload["needs_review"] is False
    saved = json.loads(report_path.read_text())
    assert saved["needs_review_count"] == 0


def test_new_records_image_folder_and_pattern(tmp_path, monkeypatch):
    frames = tmp_path / "frames"
    frames.mkdir()
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app, ["new", "demo", "--image-folder", str(frames), "--pattern", "frame_*.png"]
    )

    assert result.exit_code == 0, result.output
    project = ProjectModel.from_yaml(tmp_path / "demo.ofcd" / "project.yaml")
    assert project.data.frames_dir == str(frames.resolve())
    assert project.data.pattern == "frame_*.png"


def test_new_refuses_to_overwrite_a_project(tmp_path):
    target = tmp_path / "demo.ofcd"
    assert runner.invoke(app, ["new", "demo", str(target)]).exit_code == 0
    before = (target / "project.yaml").read_bytes()

    assert runner.invoke(app, ["new", "demo", str(target)]).exit_code != 0
    assert (target / "project.yaml").read_bytes() == before
