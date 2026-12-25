"""Background measurement of the image scale for the main window."""

from __future__ import annotations

import time

import pytest
from skimage.io import imsave

from openfcd.gui.controllers.image_scale import ImageScale
from openfcd.gui.controllers.session_controller import SessionController
from openfcd.gui.mainwindow import MainWindow
from openfcd.pipeline.scale import body_padding_px, project_scale
from tests.checkerboard_project import checkerboard, write_checkerboard_project


def _wait_until(qapp, condition) -> None:
    deadline = time.monotonic() + 20.0
    while not condition() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert condition()


def test_scale_is_measured_in_the_background_and_again_for_a_new_reference(qapp, tmp_path) -> None:
    session = SessionController()
    session.open_project(write_checkerboard_project(tmp_path))
    scale = ImageScale()

    assert scale.px_per_mm(session) is None
    _wait_until(qapp, lambda: scale.is_known(session))
    expected = project_scale(session.project, session.project_path)
    assert scale.px_per_mm(session) == expected

    session.project.geometry.pattern_period_mm *= 2
    assert scale.px_per_mm(session) is None
    _wait_until(qapp, lambda: scale.is_known(session))
    assert scale.px_per_mm(session) == pytest.approx(expected / 2)

    imsave(tmp_path / "frames" / "ref.png", checkerboard((64, 64)))
    assert not scale.is_known(session)


def test_body_padding_label_uses_the_measured_scale(qapp, tmp_path) -> None:
    window = MainWindow()
    session = window._session
    session.open_project(write_checkerboard_project(tmp_path))
    window._on_slider_frame_changed(0)
    window._refresh_current_annotation_overlay()
    _wait_until(qapp, lambda: window._image_scale.is_known(session))

    scale = project_scale(session.project, session.project_path)
    expected = body_padding_px(session.annotation, scale)
    assert expected > 0
    assert window._body_padding_px() == expected
    label = window._properties.image_properties_panel._dilate_effective
    assert f"{expected} px" in label.text()
    session.save()
    window.close()
