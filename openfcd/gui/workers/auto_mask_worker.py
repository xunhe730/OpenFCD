"""Background worker for auto-mask propagation."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from openfcd.pipeline.base import CancelledError, CancelToken


class AutoMaskWorker(QThread):
    """Run ``openfcd.pipeline.auto_mask_pipeline.run_auto_mask`` off the UI thread."""

    auto_mask_done = pyqtSignal(dict)
    auto_mask_failed = pyqtSignal(str)
    auto_mask_progress = pyqtSignal(int, str)

    def __init__(
        self,
        project_path: Path,
        *,
        backend: str = "sam2",
        fit_mode: str = "edge",
        box_method: str = "min_area_rect",
        frame_range: tuple[int, int] | None = None,
        parent_run_id: str | None = None,
    ) -> None:
        super().__init__()
        self._project_path = Path(project_path)
        self._backend = backend
        self._fit_mode = fit_mode
        self._box_method = box_method
        self._frame_range = frame_range
        self._parent_run_id = parent_run_id
        self._cancel_token = CancelToken()

    def cancel(self) -> None:
        self._cancel_token.cancel()

    def run(self) -> None:
        try:
            from openfcd.pipeline.auto_mask_pipeline import run_auto_mask

            summary = run_auto_mask(
                self._project_path,
                backend=self._backend,
                fit_mode=self._fit_mode,
                box_method=self._box_method,
                frame_range=self._frame_range,
                parent_run_id=self._parent_run_id,
                cancel=self._cancel_token,
                progress_cb=lambda pct, label: self.auto_mask_progress.emit(pct, label),
            )
            self.auto_mask_done.emit(summary)
        except CancelledError:
            self.auto_mask_failed.emit("Auto Mask cancelled")
        except Exception as exc:
            self.auto_mask_failed.emit(str(exc))
