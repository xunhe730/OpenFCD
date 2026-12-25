"""Showing a scene file in the file browser."""

from __future__ import annotations

from pathlib import Path

import pytest

from openfcd.gui.controllers import scene_coordinator


@pytest.mark.parametrize(
    ("platform", "command"),
    [
        ("darwin", ("open", ["-R", "/project/scenes/s1.json"])),
        ("win32", ("explorer", ["/select,", "/project/scenes/s1.json"])),
    ],
)
def test_file_is_selected_instead_of_opened(monkeypatch, platform, command) -> None:
    started = []
    monkeypatch.setattr(scene_coordinator.sys, "platform", platform)
    monkeypatch.setattr(
        scene_coordinator.QProcess, "startDetached", lambda *args: started.append(args)
    )
    path = Path("/project/scenes/s1.json")
    scene_coordinator.reveal_in_file_browser(path)
    assert [(program, [Path(a).as_posix() for a in args]) for program, args in started] == [
        (command[0], [Path(a).as_posix() for a in command[1]])
    ]


def test_folder_is_opened_where_selecting_is_not_supported(monkeypatch, tmp_path) -> None:
    opened = []
    monkeypatch.setattr(scene_coordinator.sys, "platform", "linux")
    monkeypatch.setattr(
        scene_coordinator.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
    )
    path = tmp_path / "s1.json"
    path.touch()
    scene_coordinator.reveal_in_file_browser(path)
    assert [Path(folder) for folder in opened] == [tmp_path]
