"""Background thread that computes one frame for preview."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal


class SingleFrameWorker(QThread):
    """Compute the height field of one frame off the UI thread.

    ``reference_resolved`` is emitted only when no cached reference was supplied.
    η has the shape of the reference image. Cancellation is reported through
    ``frame_failed``.
    """

    frame_done = pyqtSignal(object, object)  # η (mm) for the overlay, η (mm); same array
    frame_failed = pyqtSignal(str)  # error message
    frame_progress = pyqtSignal(int, str)  # pct (0-100), stage label
    reference_resolved = pyqtSignal(object)  # np.ndarray, for cache write-back

    def __init__(
        self,
        project,
        project_dir: Path,
        frame_path: Path,
        annotation,
        cached_reference=None,
    ) -> None:
        super().__init__()
        self._project = project
        self._project_dir = project_dir
        self._frame_path = frame_path
        self._annotation = annotation
        self._cached_reference = cached_reference
        from openfcd.pipeline.base import CancelToken

        self._cancel_token = CancelToken()

    def cancel(self) -> None:
        """Request cancellation of the current single-frame compute."""
        self._cancel_token.cancel()

    def run(self) -> None:
        try:
            from openfcd.pipeline.base import CancelledError
            from openfcd.pipeline.frame import (
                FrameInputsSnapshot,
                build_frame_inputs,
                compute_frame,
            )
            from openfcd.pipeline.inputs import build_geom_params, resolve_reference

            geom = build_geom_params(self._project)
            self.frame_progress.emit(2, "Loading reference…")
            self._cancel_token.check()
            if self._cached_reference is not None:
                ref_img = self._cached_reference
            else:
                ref_img = resolve_reference(self._project, self._project_dir)
                self.reference_resolved.emit(ref_img)
            self.frame_progress.emit(8, "Loading frame…")
            self._cancel_token.check()

            snapshot = FrameInputsSnapshot.from_session(
                self._annotation, self._project, geom, ref_img, self._project_dir
            )
            inputs = build_frame_inputs(snapshot, self._frame_path, fast_preview=True)
            if inputs.def_img.shape != ref_img.shape:
                self.frame_failed.emit(
                    f"Shape mismatch: ref={ref_img.shape}, frame={inputs.def_img.shape}"
                )
                return
            result = compute_frame(
                inputs,
                progress_cb=lambda pct, lbl: self.frame_progress.emit(pct, lbl),
                cancel=self._cancel_token,
            )
            self.frame_done.emit(result.eta_mm, result.eta_mm)

        except CancelledError:
            self.frame_failed.emit("Compute cancelled")
        except Exception as exc:
            self.frame_failed.emit(str(exc))
