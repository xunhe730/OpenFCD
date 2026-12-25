"""Scheduling of single-frame preview computation.

The runner does not touch widgets or session state; connected slots perform all
UI side effects.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from openfcd.gui.workers.single_frame_worker import SingleFrameWorker


class SingleFrameRunner(QObject):
    """Run one ``SingleFrameWorker`` at a time and forward its signals.

    Results carry the frame index and reference key passed to ``start_compute``,
    so that they stay valid when the selection changes meanwhile.
    """

    frame_done = pyqtSignal(int, object)  # frame index, η (mm)
    frame_failed = pyqtSignal(str)  # error message
    frame_progress = pyqtSignal(int, str)  # pct (0-100), stage label
    reference_resolved = pyqtSignal(object, object)  # reference image, its key
    worker_finished = pyqtSignal()  # emitted after QThread.finished

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker: SingleFrameWorker | None = None
        self._discarded = False

    @property
    def is_running(self) -> bool:
        return self._worker is not None

    def cancel(self, *, wait_msec: int = 0) -> None:
        """Request cancellation of the active worker and wait up to ``wait_msec`` for it."""
        worker = self._worker
        if worker is None:
            return
        worker.cancel()
        if wait_msec > 0:
            worker.wait(wait_msec)

    def discard(self) -> None:
        """Cancel the active worker and forward nothing more except its end."""
        self._discarded = True
        self.cancel()

    def start_compute(
        self,
        *,
        frame_index: int,
        project,
        project_dir: Path,
        frame_path: Path,
        annotation,
        cached_reference=None,
        reference_key: tuple | None = None,
    ) -> None:
        """Compute a frame in the background; only valid while idle."""
        if self.is_running:
            raise RuntimeError("A frame is already being computed")
        worker = SingleFrameWorker(
            project=project,
            project_dir=project_dir,
            frame_path=frame_path,
            annotation=annotation,
            cached_reference=cached_reference,
        )
        self._worker = worker
        self._discarded = False
        worker.frame_done.connect(
            lambda _overlay, eta: self._forward(self.frame_done, frame_index, eta)
        )
        worker.frame_failed.connect(lambda error: self._forward(self.frame_failed, error))
        worker.frame_progress.connect(
            lambda pct, label: self._forward(self.frame_progress, pct, label)
        )
        worker.reference_resolved.connect(
            lambda image: self._forward(self.reference_resolved, image, reference_key)
        )
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _forward(self, signal, *args) -> None:
        if not self._discarded:
            signal.emit(*args)

    def _on_worker_finished(self) -> None:
        self._worker = None
        self.worker_finished.emit()
