"""Route project-tree node keys to handlers that update the central view."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import QStackedWidget


class ViewRouter:
    """Dispatch a node key to its handler, called as ``handler(stack, ctx)``.

    Keys are case-insensitive. Unregistered keys go to the default handler.
    """

    def __init__(self, stack: QStackedWidget) -> None:
        self._stack = stack
        self._handlers: dict[str, Callable[[QStackedWidget, dict], None]] = {}
        self._default: Callable[[QStackedWidget, dict], None] | None = None

    def register(self, key: str, handler: Callable[[QStackedWidget, dict], None]) -> None:
        self._handlers[key.lower()] = handler

    def set_default(self, handler: Callable[[QStackedWidget, dict], None]) -> None:
        self._default = handler

    def route(self, key: str, ctx: dict | None = None) -> None:
        handler = self._handlers.get(key.lower(), self._default)
        if handler is not None:
            handler(self._stack, ctx or {})
