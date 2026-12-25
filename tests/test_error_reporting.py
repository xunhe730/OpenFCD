"""Failures are reported to the user and lose no work."""

from __future__ import annotations

import threading

import pytest
from PyQt6.QtWidgets import QMessageBox

from openfcd.gui.app import _report_exception
from openfcd.gui.mainwindow import MainWindow
from tests.checkerboard_project import write_checkerboard_project


@pytest.fixture
def boxes(monkeypatch) -> list[tuple[str, str]]:
    shown: list[tuple[str, str]] = []
    for kind in ("warning", "critical"):
        monkeypatch.setattr(QMessageBox, kind, lambda _p, title, text: shown.append((title, text)))
    return shown


def test_window_stays_open_when_saving_on_close_fails(qapp, tmp_path, monkeypatch, boxes) -> None:
    window = MainWindow()
    window._session.open_project(write_checkerboard_project(tmp_path))
    window.show()
    window._session.mark_dirty()

    def fail() -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Save)
    with monkeypatch.context() as patch:
        patch.setattr(window._session, "save", fail)
        assert window.close() is False
        assert window.isVisible()
        assert window._session.is_dirty
    assert [title for title, _text in boxes] == ["Save Failed"]
    assert "No space left on device" in boxes[0][1]
    assert window.close() is True


def test_unexpected_error_is_shown_instead_of_ending_the_program(qapp, boxes, capsys) -> None:
    _report_exception(ValueError, ValueError("broken value"), None)
    assert [title for title, _text in boxes] == ["Unexpected Error"]
    assert "broken value" in boxes[0][1]
    assert "ValueError: broken value" in capsys.readouterr().err


def test_error_in_a_worker_thread_opens_no_dialog(qapp, boxes, capsys) -> None:
    thread = threading.Thread(
        target=_report_exception, args=(ValueError, ValueError("in worker"), None)
    )
    thread.start()
    thread.join()
    assert boxes == []
    assert "in worker" in capsys.readouterr().err
