import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def test_scene_view_placeholder_renders(qapp):
    from openfcd.gui.scenes.scene_view_placeholder import SceneViewPlaceholder

    w = SceneViewPlaceholder()
    w.set_scene("s1", "eta_map", "Wake η", 42)
    assert "s1" in w._lbl_frames.text()
    assert "42" in w._lbl_frames.text()
    assert "Wake" in w._lbl_name.text()
