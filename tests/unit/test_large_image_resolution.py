"""Images above the preview size limit: full runs and preview QC maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from openfcd.cli import app
from openfcd.io.annotation import AnnotationSchema, PolygonData
from openfcd.io.project import OpticalLayer
from openfcd.io.store import FileSessionStore
from openfcd.pipeline import frame as frame_module
from openfcd.pipeline.compute import GeomParams
from openfcd.pipeline.frame import FrameInputsSnapshot, build_frame_inputs, compute_frame
from tests.checkerboard_project import checkerboard, write_checkerboard_project


def test_full_runs_never_use_the_reduced_preview(tmp_path: Path, monkeypatch) -> None:
    project_dir = write_checkerboard_project(tmp_path, n_frames=2)
    used: list[bool] = []
    original = frame_module.compute_frame

    def record(inputs, *args, **kwargs):
        used.append(inputs.fast_preview)
        return original(inputs, *args, **kwargs)

    monkeypatch.setattr(frame_module, "compute_frame", record)
    for workers in ("1", "2"):
        outcome = CliRunner().invoke(app, ["run", str(project_dir), "--workers", workers])
        assert outcome.exit_code == 0, outcome.output
    assert used == [False] * 4


def test_preview_of_the_reference_keeps_masks_in_place(tmp_path: Path) -> None:
    store = FileSessionStore.new(tmp_path / "p.ofcd", "p")
    store.project.geometry.optical_stack.layers = [
        OpticalLayer(thickness_mm=12.0, medium="water", n=1.333)
    ]
    image = checkerboard((600, 5000)).astype(np.float64)
    outline = [[200, 1000], [200, 1400], [400, 1400], [400, 1000]]
    annotation = AnnotationSchema(
        polygons=[PolygonData(vertices=outline, label="body")], dilate_cells=0.0
    )
    snapshot = FrameInputsSnapshot.from_session(
        annotation,
        store.project,
        GeomParams(pattern_period_mm=1.2, alpha=0.25, h_p_eff_mm=12),
        image,
    )
    inputs = build_frame_inputs(snapshot, Path("frame.png"), fast_preview=True, def_img=image)
    maps = compute_frame(inputs).qc_datasets

    body = maps["robot_occlusion_mask"] > 0.5
    rows, cols = np.nonzero(body)
    assert body.shape == image.shape
    np.testing.assert_allclose(
        [rows.min(), rows.max(), cols.min(), cols.max()], [200, 400, 1000, 1400], atol=4
    )
    assert np.all(maps["occlusion_mask"][body] > 0.5)
