"""Automatic masks of a sequence that absent frames split into intervals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from skimage.io import imsave

from openfcd.io.annotation import PolygonData
from openfcd.io.annotation import load as load_annotation
from openfcd.io.auto_mask_store import AutoMaskStore
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.auto_mask_pipeline import refit_cached_masks, run_auto_mask

BACKEND = """
import argparse, json, sys
import numpy as np
from openfcd.core.auto_mask_tracking import encode_mask_rle

parser = argparse.ArgumentParser()
parser.add_argument("--input")
parser.add_argument("--output")
args = parser.parse_args()
manifest = json.load(open(args.input))
mask = np.zeros((32, 32), dtype=bool)
mask[4:11, 4:11] = True
frames = [
    {
        "frame": rec["name"],
        "mask_rle": encode_mask_rle(mask),
        "confidence": 0.9,
        "source": "anchor" if rec["name"] in manifest["anchors"] else "propagated",
    }
    for rec in manifest["frames"]
]
print("interval of", len(frames))
json.dump({"backend": "test", "frames": frames, "failure_frames": []}, open(args.output, "w"))
"""


def _project_with_absent_frame(tmp_path: Path) -> Path:
    """Create five frames, of which the third shows no body."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(5):
        imsave(frames_dir / f"Img{i}.png", np.full((32, 32), 100, np.uint8), check_contrast=False)
    project_dir = tmp_path / "p.ofcd"
    store = FileSessionStore.new(project_dir, "p")
    store.project.data.frames_dir = str(frames_dir)
    store.project.data.pattern = "Img*.png"
    outline = PolygonData(vertices=[[4, 4], [4, 10], [10, 10], [10, 4]], label="body")
    store.annotation.frame_polygons = {"Img0.png": [outline], "Img3.png": [outline]}
    store.save()
    anchor = {"source": "manual_anchor", "visibility": "present"}
    AutoMaskStore(project_dir).initialize_workflow(
        {
            "status": "ready_to_infer",
            "anchors": {"Img0.png": anchor, "Img3.png": anchor},
            "frame_states": {"Img2.png": {"visibility": "absent"}},
        }
    )
    return project_dir


def test_all_intervals_stay_cached_and_can_be_refitted(tmp_path: Path) -> None:
    project_dir = _project_with_absent_frame(tmp_path)
    script = tmp_path / "backend.py"
    script.write_text(BACKEND)
    run_auto_mask(
        project_dir,
        backend="subprocess",
        backend_command=f"{sys.executable} {script}",
        run_id="masks",
    )

    visible = ["Img0.png", "Img1.png", "Img3.png", "Img4.png"]
    kept = AutoMaskStore(project_dir).runs_dir / "masks" / "backend"
    output = json.loads((kept / "output.json").read_text())
    assert [record["frame"] for record in output["frames"]] == visible
    manifests = [json.loads((kept / n).read_text()) for n in ("manifest.json", "manifest_2.json")]
    assert [[f["name"] for f in m["frames"]] for m in manifests] == [visible[:2], visible[2:]]
    assert "interval of 2" in (kept / "stdout_2.log").read_text()

    summary = refit_cached_masks(project_dir, fit_mode="box", box_method="axis_aligned")
    assert summary["frames_total"] == len(visible)
    polygons = load_annotation(project_dir / "annotations/default.json").frame_polygons
    assert sorted(polygons) == visible
    assert polygons["Img4.png"][0].vertex_count == 4


def test_masks_record_the_backend_that_made_them(tmp_path: Path) -> None:
    project_dir = _project_with_absent_frame(tmp_path)
    run_auto_mask(project_dir, backend="fake", run_id="masks")
    store = AutoMaskStore(project_dir)
    assert store.read_frame("masks", "Img0.png").source == "manual_anchor"
    assert store.read_frame("masks", "Img4.png").source == "fake"
