"""Run the processing pipeline in a background thread and report progress."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from openfcd.pipeline.base import CancelledError, CancelToken


class StageEvent:
    """Progress of one pipeline stage; ``progress`` is a fraction in [0, 1]."""

    def __init__(self, stage: str, progress: float, frame: int | None = None) -> None:
        self.stage = stage
        self.progress = progress
        self.frame = frame


class _RunWorker(QThread):
    """Run the preprocess, compute and postprocess stages off the UI thread."""

    stage_event = pyqtSignal(object)  # StageEvent
    run_finished = pyqtSignal(str)  # run_id
    run_failed = pyqtSignal(str)  # error message

    def __init__(
        self,
        project_path: Path,
        workers: int = -1,
        disabled_indices: frozenset[int] = frozenset(),
        frame_paths: tuple[Path, ...] | None = None,
    ) -> None:
        super().__init__()
        self._project_path = project_path
        self._workers = workers
        self._disabled_indices = disabled_indices
        self._frame_paths = tuple(frame_paths) if frame_paths is not None else None
        self._cancel_token = CancelToken()

    def run(self) -> None:
        try:
            run_id = self._run_pipeline()
        except CancelledError:
            self.run_failed.emit("Run cancelled")
        except Exception as exc:
            self.run_failed.emit(str(exc) or type(exc).__name__)
        else:
            self.run_finished.emit(run_id)

    def _run_pipeline(self) -> str:
        """Run all stages, record the run in the project and return its ID."""
        from openfcd.io.store import FileSessionStore
        from openfcd.pipeline.runner import execute_run

        # This store reads the project from disk, so GUI edits made during the
        # run have no effect on it.
        store = FileSessionStore.open(self._project_path)
        run_id = "run-latest"
        try:
            execute_run(
                store,
                run_id,
                settings=store.project.run,
                workers=self._workers,
                cancel=self._cancel_token,
                on_event=lambda event: self.stage_event.emit(
                    StageEvent(event.stage or "unknown", event.progress or 0.0, event.frame_idx)
                ),
                frame_paths=self._frame_paths,
                disabled_frame_indices=self._disabled_indices,
            )
        finally:
            store.close()
        return run_id

    def cancel(self) -> None:
        """Request cancellation, also before the thread has started its work."""
        self._cancel_token.cancel()


class RunController(QObject):
    """Start, cancel and monitor pipeline runs."""

    stage_event = pyqtSignal(object)  # StageEvent
    run_finished = pyqtSignal(str)  # run_id
    run_failed = pyqtSignal(str)  # error message

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker: _RunWorker | None = None

    @property
    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def start_run(
        self,
        project_path: str | Path,
        workers: int = -1,
        disabled_indices: frozenset[int] = frozenset(),
        frame_paths: tuple[Path, ...] | list[Path] | None = None,
        session_controller=None,
    ) -> None:
        """Start a pipeline run in a background thread.

        Pass ``session_controller`` so that the in-memory annotation is flushed
        to disk on the main thread before the worker opens its own store. If a
        run is already in progress, emit ``run_failed`` and return.
        """
        if self.is_running:
            self.run_failed.emit("Run already in progress")
            return

        if session_controller is not None:
            session_controller.flush_annotation_to_disk()

        path = Path(project_path)
        selected_paths = tuple(Path(p) for p in frame_paths) if frame_paths is not None else None
        self._worker = _RunWorker(path, workers, disabled_indices, selected_paths)
        self._worker.stage_event.connect(self.stage_event)
        self._worker.run_finished.connect(self.run_finished)
        self._worker.run_failed.connect(self.run_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def cancel(self, *, wait_msec: int = 0) -> None:
        """Request cancellation of the current run and wait up to ``wait_msec`` for it."""
        worker = self._worker
        if worker is None:
            return
        worker.cancel()
        if wait_msec > 0:
            worker.wait(wait_msec)

    def _on_worker_finished(self) -> None:
        self._worker = None
