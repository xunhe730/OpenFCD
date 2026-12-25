from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from openfcd.geometry.optical import OpticalGeometry
from openfcd.io.annotation import AnnotationSchema, load, save, validate
from openfcd.io.project import (
    DataConfig,
    GeometryConfig,
    OpticalLayer,
    OpticalStack,
    ProjectModel,
)


def _make_project() -> ProjectModel:
    return ProjectModel(
        name="test_proj",
        created="2026-04-22T00:00:00",
        geometry=GeometryConfig(
            pattern_period_mm=0.5,
            optical_stack=OpticalStack(
                preset="pattern_below_window",
                layers=[
                    OpticalLayer(thickness_mm=5.0, medium="glass", n=1.5),
                    OpticalLayer(thickness_mm=10.0, medium="water", n=1.33),
                ],
            ),
        ),
        data=DataConfig(frames_dir="/tmp/frames"),
    )


def _make_annotation() -> AnnotationSchema:
    return AnnotationSchema(
        condition="20Hz_s2",
        frame_range="0001-0500",
        anchor_frame="Img0001.jpg",
        polygons=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        roi={"x_mm": 140.0, "y_mm": 0.0},
        created="2026-04-22T00:00:00",
        note="test",
    )


def test_project_yaml_roundtrip(tmp_path):
    p = _make_project()
    yaml_path = tmp_path / "project.yaml"
    p.to_yaml(yaml_path)
    loaded = ProjectModel.from_yaml(yaml_path)
    expected = set(ProjectModel.model_fields.keys())
    assert len(expected) == 15
    for field in expected:
        assert getattr(loaded, field) == getattr(p, field)


def test_project_yaml_load_preserves_reference_candidate_graph(tmp_path):
    p = _make_project()
    p.reference.active_id = "candidate-a"
    p.reference.candidates = [
        {
            "id": "candidate-a",
            "label": "full sequence",
            "kind": "masked_mean_reconstructed",
            "artifacts": {"array": "references/candidate-a/reference.npy"},
            "graph": {
                "nodes": [
                    {"kind": "sources", "selection": "all", "count": 2},
                    {
                        "kind": "masked_stream_mean",
                        "sources": [
                            {"name": "frame_000000.png", "sha256": "a" * 64},
                            {"name": "frame_000001.png", "sha256": "b" * 64},
                        ],
                    },
                ],
            },
        }
    ]
    yaml_path = tmp_path / "project.yaml"
    p.to_yaml(yaml_path)

    loaded = ProjectModel.from_yaml(yaml_path)

    candidate = loaded.reference.candidates[0]
    assert candidate["id"] == "candidate-a"
    assert candidate["graph"]["nodes"][1]["sources"][1]["sha256"] == "b" * 64


def test_project_missing_required_fields():
    with pytest.raises(ValidationError):
        ProjectModel.model_validate({"created": "2026-04-22"})


def test_roi_config_units_are_mm():
    p = _make_project()
    assert isinstance(p.roi.x_mm, float)
    assert isinstance(p.roi.y_mm, float)
    assert p.roi.x_mm > 1.0


def test_annotation_roundtrip(tmp_path):
    ann = _make_annotation()
    path = tmp_path / "ann.json"
    save(path, ann)
    loaded = load(path)
    assert loaded.condition == ann.condition
    assert loaded.frame_range == ann.frame_range
    assert loaded.anchor_frame == ann.anchor_frame
    assert loaded.polygons == ann.polygons
    assert loaded.roi == ann.roi
    assert loaded.created == ann.created
    assert loaded.note == ann.note


def test_annotation_anchor_frame_validation():
    with pytest.raises(ValidationError):
        AnnotationSchema(
            condition="x",
            frame_range="0-1",
            anchor_frame="Img0001.png",
            polygons=[[0.0, 0.0]],
            roi={},
            created="2026-04-22",
        )


def test_annotation_validate_ok(tmp_path):
    ann = _make_annotation()
    path = tmp_path / "ann.json"
    save(path, ann)
    assert validate(path) == []


def test_annotation_validate_bad(tmp_path):
    bad = tmp_path / "bad.json"
    # A polygon with only 1 vertex is invalid (minimum is 3)
    bad.write_text('{"polygons": [{"vertices": [[0.0, 0.0]], "label": "body"}]}', encoding="utf-8")
    errs = validate(bad)
    assert len(errs) > 0


def test_optical_geometry_known_values():
    geo = GeometryConfig(
        pattern_period_mm=0.5,
        optical_stack=OpticalStack(
            preset="custom",
            layers=[
                OpticalLayer(thickness_mm=4.0, medium="glass", n=1.5),
                OpticalLayer(thickness_mm=10.0, medium="water", n=1.33),
            ],
        ),
    )
    og = OpticalGeometry(geo)
    n_top = 1.33
    expected_alpha = 1.0 - 1.0 / n_top
    expected_h = 10.0 + 4.0 * n_top / 1.5  # Moisy et al. 2009, Eq. 14
    expected_K = 1.0 / (expected_alpha * expected_h)
    assert og.alpha == pytest.approx(expected_alpha)
    assert og.h_p_eff_mm == pytest.approx(expected_h)
    assert og.K_per_mm == pytest.approx(expected_K)
    assert og.pattern_period_mm == 0.5
    assert geo.checker_cell_mm == 0.5


def test_optical_geometry_matches_snell_ray_trace():
    """Trace a vertical ray through a tilted surface and flat layers, without the small-angle formula."""
    water, plate, slope = (10.0, 1.333), (4.0, 1.49), 1e-3
    og = OpticalGeometry(
        GeometryConfig(
            pattern_period_mm=1.0,
            optical_stack=OpticalStack(
                preset="custom",
                layers=[
                    OpticalLayer(thickness_mm=plate[0], medium="acrylic", n=plate[1]),
                    OpticalLayer(thickness_mm=water[0], medium="water", n=water[1]),
                ],
            ),
        )
    )
    tilt = math.atan(slope)
    in_water = tilt - math.asin(math.sin(tilt) / water[1])
    in_plate = math.asin(water[1] * math.sin(in_water) / plate[1])
    shift = water[0] * math.tan(in_water) + plate[0] * math.tan(in_plate)
    assert og.alpha * og.h_p_eff_mm * slope == pytest.approx(shift, rel=1e-5)


def test_optical_geometry_empty_layers():
    geo = GeometryConfig(
        pattern_period_mm=0.5,
        optical_stack=OpticalStack(preset="custom", layers=[]),
    )
    with pytest.raises(ValueError):
        OpticalGeometry(geo)


def test_qc_defaults_are_present():
    project = ProjectModel(
        name="qc-defaults",
        created="2026-04-22T10:00:00+00:00",
        geometry={
            "pattern_period_mm": 1.2,
            "optical_stack": {"preset": "custom", "layers": []},
        },
        data={"frames_dir": ""},
    )

    assert project.qc.saturated_ratio_warning == pytest.approx(0.001)
    assert project.qc.invalid_ratio_warning == pytest.approx(0.20)
    assert project.qc.carrier_amp_median_min_warning == pytest.approx(1e-6)
    assert project.qc.poisson_norm_warning == pytest.approx(0.10)
    assert project.qc.poisson_norm_fail == pytest.approx(0.20)
