"""The image scale is measured, not assumed."""

import numpy as np
import pytest
from skimage.io import imsave

from openfcd.io.annotation import AnnotationSchema
from openfcd.io.project import DataConfig, GeometryConfig, OpticalStack, ProjectModel
from openfcd.pipeline.scale import body_padding_px, project_scale


def _write_checkerboard(path, px_per_cell):
    y, x = np.mgrid[:256, :256]
    k = np.pi / px_per_cell
    imsave(path, (128 + 90 * np.sin(k * x) * np.sin(k * y)).astype(np.uint8))


def _project(frames_dir):
    return ProjectModel(
        name="scale",
        created="2026-01-01T00:00:00+00:00",
        geometry=GeometryConfig(
            pattern_period_mm=2.0, optical_stack=OpticalStack(preset="custom", layers=[])
        ),
        data=DataConfig(frames_dir=str(frames_dir), pattern="Img*.png"),
    )


def test_scale_follows_the_reference(tmp_path):
    _write_checkerboard(tmp_path / "Img0.png", 8)
    project = _project(tmp_path)
    assert project_scale(project, tmp_path) == pytest.approx(4.0, rel=0.01)

    _write_checkerboard(tmp_path / "flat.png", 16)
    project.reference.source = "flat.png"
    assert project_scale(project, tmp_path) == pytest.approx(8.0, rel=0.01)


def test_scale_is_unknown_without_a_checkerboard(tmp_path):
    assert project_scale(_project(tmp_path), tmp_path) is None
    imsave(tmp_path / "Img0.png", np.full((256, 256), 128, np.uint8))
    assert project_scale(_project(tmp_path), tmp_path) is None


def test_padding_is_a_physical_distance():
    annotation = AnnotationSchema(dilate_cells=3.0, cell_mm=1.0)
    assert body_padding_px(annotation, 10.0) == 30
    assert body_padding_px(annotation, None) == 0
