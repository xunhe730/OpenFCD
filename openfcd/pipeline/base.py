"""Stage protocol, progress events and cancellation."""

import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class StageEvent:
    """Progress report emitted by a pipeline stage; ``progress`` is a fraction in [0, 1]."""

    kind: str  # "start" | "progress" | "log" | "finish" | "error" | "cancel"
    stage: str  # "preprocess" | "compute" | "postprocess"
    batch: str | None
    frame_idx: int | None
    substage: str | None
    progress: float | None
    total: int | None
    completed: int | None
    metrics: dict = field(default_factory=dict)
    run_id: str = ""
    seq: int = 0
    timestamp: float = field(default_factory=time.time)


class CancelToken:
    """Thread-safe flag for cooperative cancellation."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()

    def cancel(self) -> None:
        self._cancelled.set()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def check(self) -> None:
        """Raise CancelledError if cancellation was requested."""
        if self._cancelled.is_set():
            raise CancelledError("Operation cancelled")

    def wait(self, timeout: float) -> bool:
        """Wait up to ``timeout`` seconds for cancellation; return True if requested."""
        return self._cancelled.wait(timeout)


class CancelledError(Exception):
    pass


class Stage(Protocol):
    """A pipeline step that exchanges data with other steps through ``ctx``."""

    name: str

    def run(self, ctx: dict, cancel: CancelToken | None = None) -> Iterator[StageEvent]: ...
    def dry_run(self, ctx: dict) -> list[str]: ...
