"""Working files of the SAM2 backend belong to a single inference."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from skimage.io import imread, imsave

from openfcd.backends import sam2_mask_backend as backend

OUTLINE = {"vertices": [[3.0, 4.0], [3.0, 8.0], [7.0, 8.0], [7.0, 4.0]]}


def _write_frames(folder: Path, value: int, count: int = 4) -> list[dict]:
    folder.mkdir()
    frames = []
    for i in range(count):
        path = folder / f"{folder.name}_{i}.png"
        imsave(path, np.full((12, 12), value, dtype=np.uint8), check_contrast=False)
        frames.append({"name": path.name, "path": str(path)})
    return frames


@pytest.fixture
def seen_values(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace SAM2 by a predictor that records the brightness of its input frames."""
    seen: list[int] = []

    class Predictor:
        def init_state(self, video_dir, **kwargs):
            paths = sorted(Path(video_dir).glob("[0-9]*.jpg"))
            seen.extend(int(imread(path).mean()) for path in paths)
            self.first_anchor = len(paths)
            return len(paths)

        def add_new_mask(self, inference_state, frame_idx, obj_id, mask) -> None:
            self.first_anchor = min(self.first_anchor, frame_idx)

        def reset_state(self, state) -> None:
            return None

        def propagate_in_video(self, state, start_frame_idx=None, reverse=False):
            start = self.first_anchor if start_frame_idx is None else start_frame_idx
            mask = np.zeros((12, 12), dtype=bool)
            mask[3:8, 4:9] = True
            for index in range(start, -1, -1) if reverse else range(start, state):
                yield index, [backend.OBJ_ID], [mask]

    torch = SimpleNamespace(
        Tensor=(),
        inference_mode=lambda: nullcontext(),
        autocast=lambda *args, **kwargs: nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(backend, "_build_predictor", lambda options: (Predictor(), "cpu"))
    return seen


def _infer(work: Path, frames: list[dict], anchor: int = 0, **options) -> dict:
    work.mkdir(exist_ok=True)
    manifest = {
        "frames": frames,
        "anchors": {frames[anchor]["name"]: OUTLINE},
        "fit": {"mode": "box", "box_method": "axis_aligned"},
        "backend_options": options,
        "work_dir": str(work),
    }
    (work / "manifest.json").write_text(json.dumps(manifest))
    output = work / "output.json"
    code = backend.main(["--input", str(work / "manifest.json"), "--output", str(output)])
    result = json.loads(output.read_text())
    assert code == 0, result
    return result


@pytest.mark.parametrize(
    "options",
    [{"chunk_frames": 3}, {"keep_work_dir": True}, {"chunk_frames": 3, "keep_work_dir": True}],
)
def test_second_inference_sees_its_own_frames(tmp_path: Path, seen_values, options) -> None:
    _infer(tmp_path / "work", _write_frames(tmp_path / "dark", 40), **options)
    seen_values.clear()
    _infer(tmp_path / "work", _write_frames(tmp_path / "bright", 200), **options)
    assert seen_values
    assert all(abs(value - 200) < 5 for value in seen_values)


def test_partial_masks_cover_both_directions(tmp_path: Path, seen_values) -> None:
    result = _infer(tmp_path / "work", _write_frames(tmp_path / "dark", 40), anchor=2)
    lines = (tmp_path / "work/partial_masks.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert sorted(record["frame_index"] for record in records) == [0, 1, 2, 3]
    assert {r["frame_index"] for r in records if r["direction"] == "reverse"} == {0, 1}
    assert "video_dir" not in result["backend_meta"]
