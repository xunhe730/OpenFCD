"""Preprocess stage: collect frames, load the reference and derive the geometry."""

from __future__ import annotations

from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from openfcd.io.image import scan_frames
from openfcd.io.project import ProjectModel
from openfcd.pipeline.base import CancelToken, StageEvent


def _filter_frames(frames: list[Path], filt: str) -> list[Path]:
    """Filter frames by a ``start:end`` slice or a file name glob."""
    if ":" in filt:
        try:
            start, end = (int(part) if part else None for part in filt.split(":"))
        except ValueError:
            raise ValueError(f"Invalid frame range {filt!r}; use START:END, e.g. 0:100") from None
        return frames[start:end]
    return [f for f in frames if fnmatch(f.name, filt)]


class PreprocessStage:
    """List the frames, resolve the reference image and set up the optical geometry."""

    name: str = "preprocess"

    def run(self, ctx: dict, cancel: CancelToken | None = None) -> Iterator[StageEvent]:
        from openfcd.pipeline.inputs import build_geom_params, resolve_reference

        run_id: str = ctx.get("run_id", "")
        project: ProjectModel = ctx["project"]
        project_dir: Path = ctx["project_dir"]
        frames_dir = Path(project.data.frames_dir)
        pattern = project.data.pattern
        frames_filter: str | None = ctx.get("frames_filter")

        yield StageEvent(
            kind="start",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=0.0,
            total=None,
            completed=None,
            metrics={"action": "scanning_frames"},
            run_id=run_id,
        )

        if cancel and cancel.is_cancelled:
            yield StageEvent(
                kind="cancel",
                stage=self.name,
                batch=None,
                frame_idx=None,
                substage=None,
                progress=None,
                total=None,
                completed=None,
                metrics={},
                run_id=run_id,
            )
            return

        # The GUI passes its visible frame list; the CLI scans the frame folder.
        override = ctx.get("frame_paths_override")
        if override is not None:
            frames = [Path(p) for p in override]
        else:
            frames = scan_frames(frames_dir, pattern)
        # Frame IDs are positions in the whole sequence, also for a selection:
        # annotations and scenes refer to frames by these IDs.
        frame_ids = {path: i for i, path in enumerate(frames)}
        if frames_filter:
            frames = _filter_frames(frames, frames_filter)
        total = len(frames)
        if not total:
            raise ValueError("No frames to process. Check the frame folder, pattern and range.")

        yield StageEvent(
            kind="progress",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage="frames_scanned",
            progress=0.3,
            total=total,
            completed=total,
            metrics={"frame_count": total},
            run_id=run_id,
        )

        ref_img = resolve_reference(project, project_dir)
        ctx["reference_image"] = ref_img

        yield StageEvent(
            kind="progress",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage="reference_loaded",
            progress=0.6,
            total=total,
            completed=total,
            metrics={"ref_mode": project.reference.mode, "ref_shape": list(ref_img.shape)},
            run_id=run_id,
        )

        geom = build_geom_params(project)
        ctx["geom_params"] = geom

        ctx["frame_paths"] = frames
        ctx["frame_ids"] = [frame_ids[path] for path in frames]
        ctx["frame_count"] = total

        yield StageEvent(
            kind="progress",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage="calibration_ready",
            progress=0.9,
            total=total,
            completed=total,
            metrics={
                "alpha": round(geom.alpha, 4),
                "h_p_eff_mm": round(geom.h_p_eff_mm, 3),
                "pattern_period_mm": geom.pattern_period_mm,
            },
            run_id=run_id,
        )

        yield StageEvent(
            kind="finish",
            stage=self.name,
            batch=None,
            frame_idx=None,
            substage=None,
            progress=1.0,
            total=total,
            completed=total,
            metrics={"frame_count": total},
            run_id=run_id,
        )

    def dry_run(self, ctx: dict) -> list[str]:
        return ["scan_frames", "resolve_reference", "build_geom_params"]
