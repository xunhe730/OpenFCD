from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.stages.compute import _configure_qc_map_sampling, _write_frame_result


def test_sampled_qc_map_ids_include_both_sequence_endpoints() -> None:
    ctx = {"qc_map_policy": "sampled", "qc_map_samples": 3}
    frame_items = [(10 + i, Path(f"frame_{i:06d}.png")) for i in range(9)]

    _configure_qc_map_sampling(ctx, frame_items)

    assert ctx["qc_map_frame_indices"] == {10, 14, 18}


def test_sampled_qc_maps_keep_only_selected_frames(tmp_path: Path) -> None:
    eta = np.ones((4, 4), dtype=np.float64)
    result = SimpleNamespace(
        eta_mm=eta,
        qc_datasets={"carrier_amplitude": eta * 2.0},
        qc_attrs={},
        calibration=None,
    )
    project = SimpleNamespace(qc=None)
    ctx = {
        "qc_map_policy": "sampled",
        "qc_map_frame_indices": {0},
        "frame_calibrations": [],
    }
    path = tmp_path / "results.h5"
    with HDF5ResultStore.open(path, "w") as store:
        _write_frame_result(store, project, 0, Path("frame_000000.png"), result, ctx)
        _write_frame_result(store, project, 1, Path("frame_000001.png"), result, ctx)
        warning = SimpleNamespace(
            eta_mm=eta,
            qc_datasets={"carrier_amplitude": eta * 2.0},
            qc_attrs={"invalid_ratio": 1.0},
            calibration=None,
        )
        _write_frame_result(store, project, 2, Path("frame_000002.png"), warning, ctx)
        failed = SimpleNamespace(
            eta_mm=eta,
            qc_datasets={"carrier_amplitude": eta * 2.0},
            qc_attrs={"slope_rms": 1.0, "poisson_residual_rms": 1.0},
            calibration=None,
        )
        _write_frame_result(store, project, 3, Path("frame_000003.png"), failed, ctx)

    with HDF5ResultStore.open(path, "r") as store:
        assert store.read_frame_attrs("default", 0)["qc_maps_stored"]
        assert store.list_frame_qc("default", 0) == ["carrier_amplitude"]
        assert not store.read_frame_attrs("default", 1)["qc_maps_stored"]
        assert store.list_frame_qc("default", 1) == []
        assert not store.read_frame_attrs("default", 2)["qc_maps_stored"]
        assert store.list_frame_qc("default", 2) == []
        assert store.read_frame_attrs("default", 3)["qc_verdict"] == "FAIL"
        assert not store.read_frame_attrs("default", 3)["qc_maps_stored"]
        assert store.list_frame_qc("default", 3) == []
