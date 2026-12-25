from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from skimage.io import imsave


def test_logits_confidence_reflects_margin_and_stability() -> None:
    from openfcd.backends.sam2_mask_backend import _mask_and_confidence_from_logits

    weak = np.full((6, 6), -0.1, dtype=np.float32)
    weak[2:4, 2:4] = 0.1
    strong = np.full((6, 6), -4.0, dtype=np.float32)
    strong[2:4, 2:4] = 4.0

    weak_mask, weak_confidence = _mask_and_confidence_from_logits(weak)
    strong_mask, strong_confidence = _mask_and_confidence_from_logits(strong)

    np.testing.assert_array_equal(weak_mask, strong_mask)
    assert 0.0 <= weak_confidence < strong_confidence <= 1.0


def test_box_sam2_output_skips_edge_diagnostic_and_publishes_fit_progress(
    tmp_path, monkeypatch
) -> None:
    """Box fitting must not pay the per-frame edge-contour cost after SAM2."""
    import sys

    from openfcd.backends import sam2_mask_backend as backend

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = []
    for idx in range(2):
        path = frames_dir / f"frame_{idx:06d}.png"
        imsave(str(path), np.full((12, 12), 100, dtype=np.uint8))
        frames.append({"name": path.name, "path": str(path)})

    class Predictor:
        def add_new_mask(self, *args, **kwargs) -> None:
            return None

        def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
            assert not reverse
            mask = np.zeros((12, 12), dtype=bool)
            mask[3:8, 4:9] = True
            for index in range(2):
                yield index, [backend.OBJ_ID], [mask]

    fake_torch = SimpleNamespace(
        Tensor=(),
        inference_mode=lambda: nullcontext(),
        autocast=lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(backend, "_build_predictor", lambda options: (Predictor(), "cpu"))
    monkeypatch.setattr(
        backend, "_init_predictor_state", lambda predictor, video_dir, options: object()
    )
    monkeypatch.setattr(
        backend,
        "mask_to_body_polygon",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("edge contour must not run for Box")
        ),
    )
    published = []
    original_write = backend._write_json_atomic

    def capture(path, payload):
        published.append(dict(payload))
        original_write(path, payload)

    monkeypatch.setattr(backend, "_write_json_atomic", capture)
    manifest = {
        "frames": frames,
        "anchors": {
            frames[0]["name"]: {
                "vertices": [[3.0, 4.0], [3.0, 8.0], [7.0, 8.0], [7.0, 4.0]],
            }
        },
        "fit": {"mode": "box", "box_method": "axis_aligned"},
        "backend_options": {"progress_every_frames": 1},
        "work_dir": str(tmp_path / "work"),
    }

    result = backend._run_sam2(manifest, tmp_path / "temporary")

    assert len(result["frames"]) == 2
    assert all(record["raw_vertex_count"] is None for record in result["frames"])
    assert all(len(record["vertices"]) == 4 for record in result["frames"])
    assert any(
        item.get("stage") == "fitting_boxes" and item.get("fitted_completed") == 2
        for item in published
    )
    assert published[-1]["status"] == "complete"
    assert published[-1]["fitted_completed"] == 2


def test_reverse_propagation_starts_at_first_anchor_not_latest(tmp_path, monkeypatch) -> None:
    """Do not replay the anchor-to-anchor span after forward propagation."""
    import sys

    from openfcd.backends import sam2_mask_backend as backend

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = []
    for idx in range(3):
        path = frames_dir / f"frame_{idx:06d}.png"
        imsave(str(path), np.full((12, 12), 100, dtype=np.uint8))
        frames.append({"name": path.name, "path": str(path)})
    starts: list[int] = []

    class Predictor:
        def add_new_mask(self, *args, **kwargs) -> None:
            return None

        def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
            mask = np.zeros((12, 12), dtype=bool)
            mask[3:8, 4:9] = True
            if reverse:
                starts.append(start_frame_idx)
                assert start_frame_idx == 1
                yield 1, [backend.OBJ_ID], [mask]
                yield 0, [backend.OBJ_ID], [mask]
            else:
                yield 1, [backend.OBJ_ID], [mask]
                yield 2, [backend.OBJ_ID], [mask]

    fake_torch = SimpleNamespace(
        Tensor=(),
        inference_mode=lambda: nullcontext(),
        autocast=lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(backend, "_build_predictor", lambda options: (Predictor(), "cpu"))
    monkeypatch.setattr(
        backend, "_init_predictor_state", lambda predictor, video_dir, options: object()
    )
    result = backend._run_sam2(
        {
            "frames": frames,
            "anchors": {
                frames[1]["name"]: {"vertices": [[3.0, 4.0], [3.0, 8.0], [7.0, 8.0], [7.0, 4.0]]},
                frames[2]["name"]: {"vertices": [[3.0, 4.0], [3.0, 8.0], [7.0, 8.0], [7.0, 4.0]]},
            },
            "fit": {"mode": "box", "box_method": "axis_aligned"},
            "backend_options": {"progress_every_frames": 1},
            "work_dir": str(tmp_path / "work"),
        },
        tmp_path / "temporary",
    )

    assert starts == [1]
    assert len(result["frames"]) == 3


def test_chunked_sam2_bounds_video_state_and_hands_masks_between_windows(
    tmp_path, monkeypatch
) -> None:
    """A late anchor must not require a full-sequence SAM2 video state."""
    import sys

    from openfcd.backends import sam2_mask_backend as backend

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = []
    for idx in range(6):
        path = frames_dir / f"frame_{idx:06d}.png"
        imsave(str(path), np.full((12, 12), 100, dtype=np.uint8))
        frames.append({"name": path.name, "path": str(path)})
    states: list[int] = []

    class Predictor:
        def init_state(self, video_dir, **kwargs):
            size = len(
                [path for path in Path(video_dir).glob("*.jpg") if not path.name.startswith("._")]
            )
            states.append(size)
            return size

        def add_new_mask(self, *args, **kwargs) -> None:
            return None

        def reset_state(self, state) -> None:
            return None

        def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
            order = range(state - 1, -1, -1) if reverse else range(state)
            for index in order:
                mask = np.zeros((12, 12), dtype=bool)
                mask[3:8, 1 + index : 6 + index] = True
                yield index, [backend.OBJ_ID], [mask]

    fake_torch = SimpleNamespace(
        Tensor=(),
        inference_mode=lambda: nullcontext(),
        autocast=lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(backend, "_build_predictor", lambda options: (Predictor(), "cpu"))
    result = backend._run_sam2(
        {
            "frames": frames,
            "anchors": {
                frames[2]["name"]: {"vertices": [[3.0, 4.0], [3.0, 8.0], [7.0, 8.0], [7.0, 4.0]]},
            },
            "fit": {"mode": "box", "box_method": "axis_aligned"},
            "backend_options": {"progress_every_frames": 1, "chunk_frames": 3},
            "work_dir": str(tmp_path / "work"),
        },
        tmp_path / "temporary",
    )

    assert states == [3, 2, 3]
    assert len(result["frames"]) == 6
    assert result["frames"][2]["source"] == "anchor"
    # The second forward window overlaps frame 4.  Frame 5 must retain its
    # own local-SAM2 result (column 2), rather than copying the frame-4 seed
    # (column 3) onto the new window's first frame.
    assert result["frames"][5]["vertices"][0][1] == 2.0
    assert result["backend_meta"]["temporal_chunk_frames"] == 3
