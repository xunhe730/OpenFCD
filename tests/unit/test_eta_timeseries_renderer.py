from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from openfcd.gui.renderers.eta_timeseries import EtaTimeseriesRenderer


class _AttrOnlyResults:
    def __init__(self) -> None:
        self.read_frame_calls: list[int] = []

    def list_frames(self, batch: str) -> list[int]:
        assert batch == "default"
        return [0, 1, 2]

    def read_frame_attrs(self, batch: str, frame_id: int) -> dict:
        assert batch == "default"
        return {"eta_mean_mm": float(frame_id) + 0.25}

    def read_frame(self, batch: str, frame_id: int):
        self.read_frame_calls.append(frame_id)
        raise AssertionError("eta_mean_mm attrs should avoid frame-array reads")


class _LegacyResults:
    def __init__(self, n: int) -> None:
        self.n = n
        self.read_frame_calls: list[int] = []

    def list_frames(self, batch: str) -> list[int]:
        assert batch == "default"
        return list(range(self.n))

    def read_frame_attrs(self, batch: str, frame_id: int) -> dict:
        assert batch == "default"
        return {"status": "ok"}

    def read_frame(self, batch: str, frame_id: int):
        assert batch == "default"
        self.read_frame_calls.append(frame_id)
        return np.full((2, 2), float(frame_id))


def test_eta_timeseries_prefers_frame_mean_attrs() -> None:
    results = _AttrOnlyResults()
    fig = EtaTimeseriesRenderer().render(results, "default", SimpleNamespace())

    ax = fig.axes[0]
    line = ax.lines[0]
    assert list(line.get_xdata()) == [0, 1, 2]
    assert list(line.get_ydata()) == [0.25, 1.25, 2.25]
    assert results.read_frame_calls == []


def test_eta_timeseries_samples_legacy_results_without_attrs() -> None:
    results = _LegacyResults(n=10)
    fig = EtaTimeseriesRenderer().render(
        results,
        "default",
        SimpleNamespace(timeseries_max_points=4),
    )

    ax = fig.axes[0]
    assert len(ax.lines[0].get_xdata()) == 4
    assert results.read_frame_calls == [0, 3, 6, 9]
    assert "sampled 4/10" in ax.get_title()


def test_eta_timeseries_legacy_default_caps_frame_reads() -> None:
    results = _LegacyResults(n=100)
    fig = EtaTimeseriesRenderer().render(results, "default", SimpleNamespace())

    ax = fig.axes[0]
    assert len(ax.lines[0].get_xdata()) == 64
    assert len(results.read_frame_calls) == 64
    assert "sampled 64/100" in ax.get_title()
