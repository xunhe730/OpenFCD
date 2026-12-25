"""Edits made in the GUI during a run do not reach that run."""

from __future__ import annotations

from openfcd.gui.controllers.run_controller import _RunWorker
from openfcd.gui.controllers.session_controller import SessionController
from openfcd.io.annotation import ProfileLineData, WaveSegment, WaveStatsConfig
from openfcd.pipeline.runner import PipelineRunner
from tests.checkerboard_project import write_checkerboard_project


def test_annotation_edit_during_a_run_does_not_reach_it(qapp, tmp_path, monkeypatch) -> None:
    session = SessionController()
    session.open_project(write_checkerboard_project(tmp_path, n_frames=1))
    segments = WaveStatsConfig(segments_by_frame={"0": [WaveSegment(s_lo_mm=0.0, s_hi_mm=9.0)]})
    session.update_wave_stats_config(segments)
    session.save()
    used = []

    def iter_with_gui_edit(self, ctx, cancel=None):
        session.update_wave_stats_config(WaveStatsConfig())
        session.set_profile_line(ProfileLineData(start=(1.0, 0.0), end=(1.0, 9.0)))
        used.append(ctx["annotation"].model_copy(deep=True))
        return iter(())

    monkeypatch.setattr(PipelineRunner, "iter", iter_with_gui_edit)
    _RunWorker(session.project_path).run()

    assert used[0].wave_stats == segments
    assert used[0].profile_line is None
