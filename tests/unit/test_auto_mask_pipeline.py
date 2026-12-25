from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from skimage.io import imsave


def _make_project(tmp_path: Path):
    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.io.store import FileSessionStore

    project_dir = tmp_path / "auto_mask.ofcd"
    store = FileSessionStore.new(project_dir, "auto-mask")
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for idx in range(3):
        imsave(
            str(frames_dir / f"Img{idx:06d}.png"),
            (np.ones((32, 32)) * (100 + idx)).astype(np.uint8),
        )
    imsave(str(frames_dir / "ref.png"), (np.ones((32, 32)) * 120).astype(np.uint8))
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "Img*.png"
    store.project.reference.mode = "use_existing"
    store.project.reference.source = "ref.png"
    store._annotation = AnnotationSchema(
        frame_polygons={
            "Img000000.png": [
                PolygonData(
                    vertices=[[4.0, 4.0], [4.0, 10.0], [10.0, 10.0], [10.0, 4.0]],
                    label="body",
                    visible=True,
                )
            ]
        },
        note="keep me",
    )
    store.save()
    store.close()
    return project_dir


def test_fake_backend_preserves_anchor_and_writes_canonical_body_polygons(tmp_path: Path) -> None:
    from openfcd.io.annotation import load as load_annotation
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    summary = run_auto_mask(project_dir, backend="fake")

    ann = load_annotation(project_dir / "annotations" / "default.json")
    assert sorted(ann.frame_polygons) == ["Img000000.png", "Img000001.png", "Img000002.png"]
    assert ann.note == "keep me"
    assert ann.frame_polygons["Img000000.png"][0].vertices == [
        [4.0, 4.0],
        [4.0, 10.0],
        [10.0, 10.0],
        [10.0, 4.0],
    ]
    for frame_name, polys in ann.frame_polygons.items():
        assert len(polys) == 1, frame_name
        assert polys[0].label == "body"
        assert polys[0].visible is True
        assert len(polys[0].vertices) >= 3

    report_path = project_dir / "annotations" / "auto_mask_report.json"
    report = json.loads(report_path.read_text())
    assert summary["frames_total"] == 3
    assert report["backend"] == "fake"
    assert report["anchors"] == ["Img000000.png"]
    assert [f["frame"] for f in report["frames"]] == [
        "Img000000.png",
        "Img000001.png",
        "Img000002.png",
    ]
    assert report["frames"][0]["source"] == "anchor"
    assert report["frames"][1]["source"] == "propagated"


def test_auto_mask_run_writes_non_active_hdf5_candidate(tmp_path: Path) -> None:
    from openfcd.io.auto_mask_store import AutoMaskStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    summary = run_auto_mask(project_dir, backend="fake", run_id="candidate-001")

    auto_store = AutoMaskStore(project_dir)
    manifest = auto_store.load_manifest("candidate-001")
    workflow = auto_store.load_workflow()
    assert summary["candidate_run_id"] == "candidate-001"
    assert manifest["status"] == "candidate"
    assert manifest["anchors"] == ["Img000000.png"]
    assert auto_store.load_active() is None
    assert workflow is not None
    assert workflow["candidate_run_id"] == "candidate-001"
    assert workflow["status"] == "ready_to_accept"
    anchor = auto_store.read_frame("candidate-001", "Img000000.png")
    propagated = auto_store.read_frame("candidate-001", "Img000001.png")
    assert anchor.source == "manual_anchor"
    assert anchor.confidence == 1.0
    assert anchor.robot_mask.any()
    assert propagated.source == "fake"
    assert propagated.robot_mask.any()


def test_existing_workflow_prevents_predictions_becoming_anchors_on_rerun(
    tmp_path: Path,
) -> None:
    from openfcd.io.auto_mask_store import AutoMaskStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    run_auto_mask(project_dir, backend="fake", run_id="candidate-001")
    second = run_auto_mask(project_dir, backend="fake", run_id="candidate-002")

    report = json.loads(Path(second["report"]).read_text())
    manifest = AutoMaskStore(project_dir).load_manifest("candidate-002")
    assert report["anchors"] == ["Img000000.png"]
    assert manifest["anchors"] == ["Img000000.png"]


def test_local_reinference_copies_parent_frames_outside_range(tmp_path: Path) -> None:
    from openfcd.io.annotation import PolygonData, load, save
    from openfcd.io.auto_mask_store import AutoMaskStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    run_auto_mask(project_dir, backend="fake", run_id="parent")
    auto_store = AutoMaskStore(project_dir)
    parent_first = auto_store.read_frame("parent", "Img000000.png").robot_mask
    parent_last = auto_store.read_frame("parent", "Img000002.png").robot_mask

    annotation_path = project_dir / "annotations" / "default.json"
    annotation = load(annotation_path)
    annotation.frame_polygons["Img000001.png"] = [
        PolygonData(
            vertices=[[15.0, 15.0], [15.0, 24.0], [24.0, 24.0], [24.0, 15.0]],
            label="body",
        )
    ]
    save(annotation_path, annotation)
    workflow = auto_store.load_workflow()
    assert workflow is not None
    workflow["anchors"]["Img000001.png"] = {
        "source": "manual_override",
        "visibility": "partial",
    }
    auto_store.save_workflow(workflow)

    run_auto_mask(
        project_dir,
        backend="fake",
        parent_run_id="parent",
        frame_range=(1, 1),
        run_id="child",
    )

    child_first = auto_store.read_frame("child", "Img000000.png")
    child_middle = auto_store.read_frame("child", "Img000001.png")
    child_last = auto_store.read_frame("child", "Img000002.png")
    np.testing.assert_array_equal(child_first.robot_mask, parent_first)
    np.testing.assert_array_equal(child_last.robot_mask, parent_last)
    assert child_middle.source == "manual_override"
    assert child_middle.visibility == "partial"
    assert not np.array_equal(
        child_middle.robot_mask,
        auto_store.read_frame("parent", "Img000001.png").robot_mask,
    )
    assert auto_store.load_manifest("child")["parent_run_id"] == "parent"
    assert [record["frame"] for record in auto_store.load_qc("child")["frames"]] == [
        "Img000000.png",
        "Img000001.png",
        "Img000002.png",
    ]


def test_absent_frame_splits_propagation_and_requires_reentry_anchor(
    tmp_path: Path,
) -> None:
    from openfcd.io.annotation import PolygonData, load, save
    from openfcd.io.auto_mask_store import AutoMaskStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    auto_store = AutoMaskStore(project_dir)
    auto_store.initialize_workflow(
        {
            "status": "ready_to_infer",
            "anchors": {
                "Img000000.png": {
                    "source": "manual_anchor",
                    "visibility": "present",
                }
            },
            "frame_states": {
                "Img000001.png": {"visibility": "absent"},
            },
        }
    )

    with pytest.raises(ValueError, match="each visible interval"):
        run_auto_mask(project_dir, backend="fake", run_id="missing-reentry-anchor")

    annotation_path = project_dir / "annotations" / "default.json"
    annotation = load(annotation_path)
    annotation.frame_polygons["Img000002.png"] = [
        PolygonData(
            vertices=[[16.0, 16.0], [16.0, 24.0], [24.0, 24.0], [24.0, 16.0]],
            label="body",
        )
    ]
    save(annotation_path, annotation)
    workflow = auto_store.load_workflow()
    assert workflow is not None
    workflow["anchors"]["Img000002.png"] = {
        "source": "manual_override",
        "visibility": "present",
    }
    auto_store.save_workflow(workflow)

    run_auto_mask(project_dir, backend="fake", run_id="split-ok")
    absent = auto_store.read_frame("split-ok", "Img000001.png")
    reentered = auto_store.read_frame("split-ok", "Img000002.png")
    assert absent.visibility == "absent"
    assert not absent.robot_mask.any()
    assert reentered.source == "manual_override"
    assert reentered.robot_mask.any()


def test_soft_prior_flags_order_of_magnitude_area_jump() -> None:
    from openfcd.core.auto_mask_tracking import mask_quality_flags

    prev = {"area": 100.0, "centroid": (10.0, 10.0), "bbox": (5.0, 5.0, 10.0, 10.0)}
    cur = {"area": 2500.0, "centroid": (12.0, 11.0), "bbox": (0.0, 0.0, 50.0, 50.0)}
    flags = mask_quality_flags(cur, prev)
    assert "area_jump" in flags


def test_mask_fit_helpers_emit_box_and_limited_edge_vertices() -> None:
    from openfcd.core.auto_mask_tracking import mask_to_body_polygon, mask_to_box_polygon

    mask = np.zeros((32, 32), dtype=bool)
    mask[6:20, 8:24] = True

    box = mask_to_box_polygon(mask)
    assert box is not None
    assert box.label == "body"
    assert box.visible is True
    assert len(box.vertices) == 4

    edge = mask_to_body_polygon(mask, tolerance=0.0, max_vertices=8)
    assert edge is not None
    assert 3 <= len(edge.vertices) <= 8


def test_annotation_fingerprint_changes_when_frame_polygons_change(tmp_path: Path) -> None:
    from openfcd.io.annotation import PolygonData
    from openfcd.io.store import FileSessionStore

    project_dir = _make_project(tmp_path)
    store = FileSessionStore.open(project_dir)
    before = store.config_fingerprint()
    store.annotation.frame_polygons["Img000001.png"] = [
        PolygonData(vertices=[[1.0, 1.0], [1.0, 4.0], [4.0, 4.0]], label="body")
    ]
    after = store.config_fingerprint()
    store.close()
    assert before != after


def test_subprocess_backend_accepts_mask_rle_output(tmp_path: Path) -> None:
    import sys

    from openfcd.core.auto_mask_tracking import encode_mask_rle
    from openfcd.io.annotation import load as load_annotation
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    backend = tmp_path / "backend.py"
    mask = np.zeros((32, 32), dtype=bool)
    mask[12:20, 14:22] = True
    rle = encode_mask_rle(mask)
    backend.write_text(
        """
import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
manifest = json.loads(open(args.input).read())
rle = REPLACE_RLE
frames = []
for rec in manifest['frames']:
    frames.append({'frame': rec['name'], 'mask_rle': rle, 'confidence': 0.8})
open(args.output, 'w').write(json.dumps({
    'backend': 'contract-test',
    'frames': frames,
    'failure_frames': [],
    'backend_meta': {'versions': {'contract': 'test'}},
}))
""".replace("REPLACE_RLE", repr(rle))
    )

    summary = run_auto_mask(
        project_dir,
        backend="subprocess",
        backend_command=f"{sys.executable} {backend}",
        overwrite=True,
    )

    assert summary["frames_written"] == 3
    ann = load_annotation(project_dir / "annotations" / "default.json")
    poly = ann.frame_polygons["Img000001.png"][0]
    assert poly.label == "body"
    assert poly.visible is True
    assert len(poly.vertices) >= 3
    report = json.loads((project_dir / "annotations" / "auto_mask_report.json").read_text())
    assert (
        report["backend_meta"]["backend_report"]["backend_meta"]["versions"]["contract"] == "test"
    )
    assert [rec["confidence"] for rec in report["frames"]] == [0.8, 0.8, 0.8]


def test_subprocess_raw_rle_is_persisted_without_polygon_round_trip(tmp_path: Path) -> None:
    import sys

    from openfcd.core.auto_mask_tracking import encode_mask_rle
    from openfcd.io.auto_mask_store import AutoMaskStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    expected = np.zeros((32, 32), dtype=bool)
    expected[3:9, 17:29] = True
    rle = encode_mask_rle(expected)
    backend = tmp_path / "raw_backend.py"
    backend.write_text(
        """
import argparse, json
parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
manifest = json.loads(open(args.input).read())
frames = [
    {'frame': rec['name'], 'mask_rle': RLE, 'confidence': 0.73}
    for rec in manifest['frames']
]
open(args.output, 'w').write(json.dumps({'backend': 'raw-test', 'frames': frames}))
""".replace("RLE", repr(rle)),
        encoding="utf-8",
    )

    run_auto_mask(
        project_dir,
        backend="subprocess",
        backend_command=f"{sys.executable} {backend}",
        overwrite=True,
        run_id="raw-rle",
    )

    saved = AutoMaskStore(project_dir).read_frame("raw-rle", "Img000001.png")
    np.testing.assert_array_equal(saved.robot_mask, expected)
    assert saved.confidence == pytest.approx(0.73)
    assert not (project_dir / "annotations" / "auto_mask" / "active.json").exists()


def test_fit_mode_box_writes_four_vertex_polygons_and_report(tmp_path: Path) -> None:
    from openfcd.io.annotation import load as load_annotation
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    summary = run_auto_mask(project_dir, backend="fake", fit_mode="box", overwrite=True)

    assert summary["fit_mode"] == "box"
    ann = load_annotation(project_dir / "annotations" / "default.json")
    assert all(len(polys[0].vertices) == 4 for polys in ann.frame_polygons.values())
    report = json.loads((project_dir / "annotations" / "auto_mask_report.json").read_text())
    assert report["fit"]["mode"] == "box"
    assert all(rec["fit_mode_applied"] == "box" for rec in report["frames"])
    assert all(rec["canonical_vertex_count"] == 4 for rec in report["frames"])


def test_project_mask_policy_selects_axis_aligned_box_without_cli_flags(tmp_path: Path) -> None:
    """Dataset policy must win when callers leave the CLI/UI fit unset."""
    from openfcd.io.annotation import load as load_annotation
    from openfcd.io.store import FileSessionStore
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    store = FileSessionStore.open(project_dir)
    store.project.mask.auto_fit_mode = "box"
    store.project.mask.auto_box_method = "axis_aligned"
    store.save()
    store.close()

    summary = run_auto_mask(project_dir, backend="fake", overwrite=True)

    assert summary["fit_mode"] == "box"
    assert summary["box_method"] == "axis_aligned"
    annotation = load_annotation(project_dir / "annotations" / "default.json")
    assert all(len(polys[0].vertices) == 4 for polys in annotation.frame_polygons.values())
    report = json.loads((project_dir / "annotations" / "auto_mask_report.json").read_text())
    assert report["fit"]["mode"] == "box"
    assert report["fit"]["box_method"] == "axis_aligned"


def test_cached_sam2_rle_can_be_refit_as_boxes_without_model(tmp_path: Path) -> None:
    from openfcd.core.auto_mask_tracking import encode_mask_rle
    from openfcd.io.annotation import load as load_annotation
    from openfcd.pipeline.auto_mask_pipeline import refit_cached_masks

    project_dir = _make_project(tmp_path)
    mask = np.zeros((32, 32), dtype=bool)
    mask[6:20, 8:24] = True
    rle = encode_mask_rle(mask)
    cached = project_dir / "annotations" / "auto_mask_backend" / "output.json"
    cached.parent.mkdir(parents=True)
    cached.write_text(
        json.dumps(
            {
                "backend": "sam2",
                "frames": [
                    {
                        "frame": f"Img{idx:06d}.png",
                        "mask_rle": rle,
                        "confidence": 0.9,
                        "source": "anchor" if idx == 0 else "propagated",
                    }
                    for idx in range(3)
                ],
            }
        )
    )

    summary = refit_cached_masks(project_dir, fit_mode="box", box_method="axis_aligned")

    assert summary["backend"] == "cached_sam2_rle"
    assert summary["fit_mode"] == "box"
    annotation = load_annotation(project_dir / "annotations" / "default.json")
    assert all(len(polys[0].vertices) == 4 for polys in annotation.frame_polygons.values())
    report = json.loads((project_dir / "annotations" / "auto_mask_report.json").read_text())
    assert report["backend"] == "cached_sam2_rle"
    assert report["fit"]["box_method"] == "axis_aligned"
    assert report["anchors"] == ["Img000000.png"]


def test_subprocess_manifest_v2_contains_fit_contract(tmp_path: Path) -> None:
    import sys

    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    captured = tmp_path / "manifest_copy.json"
    backend = tmp_path / "backend.py"
    backend.write_text(
        f"""
import argparse, json, shutil
parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
manifest = json.loads(open(args.input).read())
shutil.copyfile(args.input, {str(captured)!r})
frames = []
for rec in manifest['frames']:
    frames.append({{
        'frame': rec['name'],
        'vertices': [[4.0, 4.0], [4.0, 12.0], [12.0, 12.0], [12.0, 4.0]],
        'confidence': 0.7,
        'fit_mode_requested': manifest['fit']['mode'],
        'fit_mode_applied': manifest['fit']['mode'],
        'canonical_vertex_count': 4,
    }})
open(args.output, 'w').write(json.dumps({{'backend': 'contract-test', 'frames': frames}}))
"""
    )

    run_auto_mask(
        project_dir,
        backend="subprocess",
        backend_command=f"{sys.executable} {backend}",
        fit_mode="box",
        box_method="axis_aligned",
        overwrite=True,
    )

    manifest = json.loads(captured.read_text())
    assert manifest["schema_version"] == 2
    assert manifest["task"] == "auto_mask"
    assert manifest["canonical_output"]["label"] == "body"
    assert manifest["fit"]["mode"] == "box"
    assert manifest["fit"]["box_method"] == "axis_aligned"


def test_default_sam2_backend_command_is_subprocess_only() -> None:
    from openfcd.pipeline.auto_mask_pipeline import AutoMaskOptions, _default_backend_command

    cmd = _default_backend_command(AutoMaskOptions(backend="sam2"))
    assert cmd[-2:] == ["-m", "openfcd.backends.sam2_mask_backend"]


def test_backend_command_is_split_like_the_platform_does() -> None:
    from openfcd.pipeline.auto_mask_pipeline import _split_command

    posix = _split_command("python '/my tools/mask.py' --model=a\\ b", windows=False)
    assert posix == ["python", "/my tools/mask.py", "--model=a b"]
    windows = _split_command(
        r'C:\Python\python.exe "C:\my tools\mask.py" --model="a b"', windows=True
    )
    assert windows == [r"C:\Python\python.exe", r"C:\my tools\mask.py", "--model=a b"]


def test_sam2_backend_main_creates_missing_work_dir(monkeypatch, tmp_path: Path) -> None:
    from openfcd.backends import sam2_mask_backend

    manifest = tmp_path / "manifest.json"
    work_dir = tmp_path / "missing" / "work"
    output = tmp_path / "missing" / "out" / "output.json"
    manifest.write_text(
        json.dumps(
            {
                "frames": [],
                "anchors": {},
                "work_dir": str(work_dir),
                "backend_options": {},
            }
        ),
        encoding="utf-8",
    )

    def _fake_run_sam2(_manifest, actual_work_dir):
        assert work_dir.exists()
        assert actual_work_dir.parent == work_dir
        return {"backend": "sam2", "frames": [], "failure_frames": []}

    monkeypatch.setattr(sam2_mask_backend, "_run_sam2", _fake_run_sam2)

    code = sam2_mask_backend.main(["--input", str(manifest), "--output", str(output)])

    assert code == 0
    assert output.exists()
    assert json.loads(output.read_text())["backend"] == "sam2"


def test_sam2_video_preparation_reports_each_frame(tmp_path: Path) -> None:
    from openfcd.backends.sam2_mask_backend import _prepare_video_dir

    source = tmp_path / "source"
    source.mkdir()
    frames = []
    for idx in range(2):
        path = source / f"frame_{idx:06d}.png"
        imsave(str(path), np.full((8, 8), 100 + idx, dtype=np.uint8))
        frames.append({"name": path.name, "path": str(path)})
    reported: list[tuple[int, str]] = []

    video_dir, names = _prepare_video_dir(
        frames, tmp_path / "work", lambda done, name: reported.append((done, name))
    )

    assert names == ["frame_000000.png", "frame_000001.png"]
    assert reported == [(1, "frame_000000.png"), (2, "frame_000001.png")]
    assert sorted(
        path.name for path in video_dir.glob("*.jpg") if not path.name.startswith("._")
    ) == ["000000.jpg", "000001.jpg"]


def test_sam2_backend_forwards_memory_offload_options(tmp_path: Path) -> None:
    from openfcd.backends.sam2_mask_backend import _init_predictor_state

    class _Predictor:
        def __init__(self) -> None:
            self.args = None
            self.kwargs = None

        def init_state(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs
            return {"ok": True}

    predictor = _Predictor()
    video_dir = tmp_path / "frames"
    state = _init_predictor_state(
        predictor,
        video_dir,
        {
            "offload_video_to_cpu": True,
            "offload_state_to_cpu": True,
            "async_loading_frames": True,
        },
    )

    assert state == {"ok": True}
    assert predictor.args == (str(video_dir),)
    assert predictor.kwargs == {
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": True,
        "async_loading_frames": True,
    }


def test_auto_mask_review_renders_contact_sheet(tmp_path: Path) -> None:
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask
    from openfcd.pipeline.auto_mask_review import render_auto_mask_review

    project_dir = _make_project(tmp_path)
    run_auto_mask(project_dir, backend="fake")
    output = tmp_path / "review.png"

    summary = render_auto_mask_review(project_dir, output=output, max_frames=2)

    assert summary.frames_rendered == 2
    assert summary.anchors_count == 1
    assert output.exists()
    assert output.stat().st_size > 0


def test_confirm_auto_mask_frame_updates_review_state(tmp_path: Path) -> None:
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask
    from openfcd.pipeline.auto_mask_review import confirm_auto_mask_frame

    project_dir = _make_project(tmp_path)
    run_auto_mask(project_dir, backend="fake")
    report_path = project_dir / "annotations" / "auto_mask_report.json"
    report = json.loads(report_path.read_text())
    report["frames"][1]["needs_review"] = True
    report["needs_review_count"] = 1
    report_path.write_text(json.dumps(report), encoding="utf-8")

    updated = confirm_auto_mask_frame(project_dir, "Img000001.png")

    assert updated["confirmed"] is True
    assert updated["needs_review"] is False
    assert updated["review_status"] == "confirmed"
    saved = json.loads(report_path.read_text())
    assert saved["needs_review_count"] == 0
    assert saved["frames"][1]["confirmed"] is True


def test_subprocess_backend_can_be_cancelled(tmp_path: Path) -> None:
    import sys
    import threading

    import pytest

    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask
    from openfcd.pipeline.base import CancelledError, CancelToken

    project_dir = _make_project(tmp_path)
    backend = tmp_path / "sleep_backend.py"
    backend.write_text(
        """
import time
time.sleep(10)
"""
    )
    cancel = CancelToken()
    timer = threading.Timer(0.2, cancel.cancel)
    timer.start()
    try:
        with pytest.raises(CancelledError):
            run_auto_mask(
                project_dir,
                backend="subprocess",
                backend_command=f"{sys.executable} {backend}",
                cancel=cancel,
            )
    finally:
        timer.cancel()


def test_subprocess_backend_does_not_deadlock_when_stderr_exceeds_pipe_capacity(
    tmp_path: Path,
) -> None:
    import sys
    import threading

    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask
    from openfcd.pipeline.base import CancelToken

    project_dir = _make_project(tmp_path)
    backend = tmp_path / "noisy_backend.py"
    backend.write_text(
        """
import argparse, json, sys
parser = argparse.ArgumentParser()
parser.add_argument('--input', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
manifest = json.loads(open(args.input).read())
sys.stderr.write('progress\\r' * 300000)
sys.stderr.flush()
frames = [
    {
        'frame': rec['name'],
        'vertices': [[4.0, 4.0], [4.0, 12.0], [12.0, 12.0], [12.0, 4.0]],
    }
    for rec in manifest['frames']
]
open(args.output, 'w').write(json.dumps({'backend': 'noisy', 'frames': frames}))
"""
    )
    cancel = CancelToken()
    timer = threading.Timer(2.0, cancel.cancel)
    timer.start()
    try:
        summary = run_auto_mask(
            project_dir,
            backend="subprocess",
            backend_command=f"{sys.executable} {backend}",
            cancel=cancel,
        )
    finally:
        timer.cancel()

    assert summary["frames_written"] == 3
    stderr_log = project_dir / "annotations" / "auto_mask_backend" / "backend_stderr.log"
    assert stderr_log.stat().st_size > 1024 * 1024


def test_edits_saved_during_inference_are_kept(tmp_path: Path) -> None:
    from openfcd.io.annotation import load, save
    from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

    project_dir = _make_project(tmp_path)
    path = project_dir / "annotations" / "default.json"

    def edit(pct: int, _label: str) -> None:
        if pct == 10:
            annotation = load(path)
            annotation.dilate_cells = 7.5
            save(path, annotation)

    run_auto_mask(project_dir, backend="fake", progress_cb=edit)
    annotation = load(path)
    assert annotation.dilate_cells == 7.5
    assert len(annotation.frame_polygons) == 3
