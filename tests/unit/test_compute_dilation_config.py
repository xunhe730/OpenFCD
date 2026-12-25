from __future__ import annotations


def test_frame_inputs_snapshot_uses_annotation_near_field_margin() -> None:
    import numpy as np

    from openfcd.io.annotation import AnnotationSchema
    from openfcd.io.project import ProjectModel
    from openfcd.pipeline.compute import GeomParams
    from openfcd.pipeline.frame import FrameInputsSnapshot

    project = ProjectModel(
        name="p",
        created="now",
        geometry={"pattern_period_mm": 1.2, "optical_stack": {"preset": "custom", "layers": []}},
        data={"frames_dir": ""},
    )
    ann = AnnotationSchema(dilate_cells=2.0, cell_mm=1.0)
    ctx = {
        "project": project,
        "reference_image": np.zeros((8, 8)),
        "geom_params": GeomParams(pattern_period_mm=1.2, alpha=1.0, h_p_eff_mm=1.0),
        "annotation": ann,
    }
    snap = FrameInputsSnapshot.from_run_context(ctx)
    assert snap.robot_pad_mm == 2.0
