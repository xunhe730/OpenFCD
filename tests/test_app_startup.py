"""Import errors during startup of the desktop application."""

from __future__ import annotations

import builtins

import pytest

from openfcd.gui import app


def _fail_import(monkeypatch, name: str) -> None:
    real_import = builtins.__import__

    def fake_import(module, *args, **kwargs):
        if module.startswith(name):
            raise ModuleNotFoundError(f"No module named {module!r}", name=module)
        return real_import(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_missing_pyqt6_is_explained(monkeypatch) -> None:
    _fail_import(monkeypatch, "PyQt6")
    with pytest.raises(SystemExit, match="PyQt6 is not installed"):
        app.main()


def test_other_import_errors_are_not_blamed_on_pyqt6(monkeypatch) -> None:
    _fail_import(monkeypatch, "openfcd.gui.mainwindow")
    with pytest.raises(ModuleNotFoundError, match="openfcd.gui.mainwindow"):
        app.main()
