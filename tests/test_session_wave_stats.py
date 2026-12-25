"""The session controller stores wave-statistics settings and profile lines."""

from __future__ import annotations

import tempfile

import pytest

from openfcd.gui.controllers.session_controller import SessionController
from openfcd.io.annotation import ProfileLineData, WaveSegment, WaveStatsConfig


class TestSessionControllerUpdateWaveStats:
    def test_writes_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SessionController()
            ctrl.new_project(name="ws_test", location=tmp)
            seg = WaveSegment(s_lo_mm=1.0, s_hi_mm=5.0)
            config = WaveStatsConfig(
                peak_prominence_k=0.7,
                segments_by_frame={"3": [seg]},
            )
            ctrl.update_wave_stats_config(config)
            ann = ctrl.annotation
            assert ann is not None
            assert ann.wave_stats is not None
            assert ann.wave_stats.peak_prominence_k == pytest.approx(0.7)
            frame_segs = ann.wave_stats.segments_for_frame(3)
            assert len(frame_segs) == 1
            assert frame_segs[0].s_lo_mm == pytest.approx(1.0)

    def test_noop_without_project(self) -> None:
        ctrl = SessionController()
        ctrl.update_wave_stats_config(WaveStatsConfig(peak_prominence_k=0.4))  # must not raise


class TestSessionControllerSetProfileLine:
    def test_writes_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctrl = SessionController()
            ctrl.new_project(name="pl_test", location=tmp)
            line = ProfileLineData(start=(0.0, 0.0), end=(100.0, 200.0))
            ctrl.set_profile_line(line)
            ann = ctrl.annotation
            assert ann is not None
            assert ann.profile_line is not None
            assert ann.profile_line.end == pytest.approx((100.0, 200.0))

    def test_noop_without_project(self) -> None:
        ctrl = SessionController()
        ctrl.set_profile_line(ProfileLineData(start=(0.0, 0.0), end=(1.0, 1.0)))  # must not raise
