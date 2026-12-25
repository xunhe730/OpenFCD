from __future__ import annotations

import numpy as np


def test_body_polygon_lookup_accepts_frame_name_for_postprocess_path() -> None:
    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    ann = AnnotationSchema(
        frame_polygons={
            "Img000123.png": [
                PolygonData(vertices=[[1.0, 2.0], [1.0, 5.0], [4.0, 5.0]], label="body")
            ]
        }
    )
    poly = resolve_body_polygon_for_frame(ann, frame_idx=123, frame_name="Img000123.png")
    assert poly is not None
    np.testing.assert_allclose(poly, np.array([[1.0, 2.0], [1.0, 5.0], [4.0, 5.0]]))


def test_body_polygon_lookup_ignores_non_body_and_invisible() -> None:
    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    ann = AnnotationSchema(
        frame_polygons={
            "Img000001.png": [
                PolygonData(vertices=[[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]], label="noise"),
                PolygonData(
                    vertices=[[2.0, 2.0], [2.0, 4.0], [4.0, 4.0]], label="body", visible=False
                ),
                PolygonData(
                    vertices=[[5.0, 5.0], [5.0, 8.0], [8.0, 8.0]], label="body", visible=True
                ),
            ]
        }
    )
    poly = resolve_body_polygon_for_frame(ann, frame_idx=1, frame_name="Img000001.png")
    assert poly is not None
    np.testing.assert_allclose(poly, np.array([[5.0, 5.0], [5.0, 8.0], [8.0, 8.0]]))


def test_body_polygon_lookup_falls_back_to_visible_global_body() -> None:
    from openfcd.io.annotation import AnnotationSchema, PolygonData
    from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame

    ann = AnnotationSchema(
        polygons=[PolygonData(vertices=[[1.0, 1.0], [1.0, 3.0], [3.0, 3.0]], label="body")]
    )
    poly = resolve_body_polygon_for_frame(ann, frame_idx=7, frame_name="Img000007.png")
    assert poly is not None
    np.testing.assert_allclose(poly, np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 3.0]]))
