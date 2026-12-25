"""Lossless HDF5 result storage must not change any scientific values."""

from __future__ import annotations

import h5py
import numpy as np

from openfcd.io.result import HDF5ResultStore


def _write(path, *, compression: str | None) -> None:
    eta = np.tile(np.linspace(-1.0, 1.0, 128, dtype=np.float64), (96, 1))
    qc = {
        "carrier_amplitude": eta * 2.0,
        "valid_mask": eta > -0.5,
        "artifact_mask": eta < -0.95,
    }
    with HDF5ResultStore.open(path, "w", compression=compression, compression_level=1) as store:
        store.write_frame("default", 0, eta, {"status": "ok"}, qc_datasets=qc)
        store.write_batch("default", {"eta_mean": eta, "eta_rms": np.abs(eta)}, {})


def test_gzip_result_store_is_lossless_and_records_policy(tmp_path) -> None:
    plain = tmp_path / "plain.h5"
    compressed = tmp_path / "gzip.h5"
    _write(plain, compression=None)
    _write(compressed, compression="gzip")

    with h5py.File(plain, "r") as lhs, h5py.File(compressed, "r") as rhs:
        assert rhs.attrs["result_storage_compression"] == "gzip"
        assert rhs.attrs["result_storage_compression_level"] == 1
        for name in (
            "batches/default/frames/0",
            "batches/default/qc/0/carrier_amplitude",
            "batches/default/qc/0/valid_mask",
            "batches/default/qc/0/artifact_mask",
            "batches/default/eta_mean",
            "batches/default/eta_rms",
        ):
            assert rhs[name].compression == "gzip"
            np.testing.assert_array_equal(lhs[name][...], rhs[name][...])
    assert compressed.stat().st_size < plain.stat().st_size


def test_default_store_retains_legacy_uncompressed_policy(tmp_path) -> None:
    path = tmp_path / "default.h5"
    _write(path, compression=None)
    with h5py.File(path, "r") as handle:
        assert handle.attrs["result_storage_compression"] == "none"
        assert handle.attrs["result_storage_compression_level"] == 0
        assert handle["batches/default/frames/0"].compression is None


def test_float32_storage_downcasts_only_floating_rasters(tmp_path) -> None:
    path = tmp_path / "float32.h5"
    eta = np.array([[1.0 / 3.0, 2.0 / 3.0]], dtype=np.float64)
    qc = {
        "carrier_amplitude": eta * 2.0,
        "valid_mask": np.array([[True, False]], dtype=bool),
    }
    with HDF5ResultStore.open(path, "w", storage_dtype="float32") as store:
        store.write_frame("default", 0, eta, {"status": "ok"}, qc_datasets=qc)
        store.write_batch("default", {"eta_mean": eta}, {})

    with h5py.File(path, "r") as handle:
        assert handle.attrs["result_storage_dtype"] == "float32"
        assert handle["batches/default/frames/0"].dtype == np.dtype("float32")
        assert handle["batches/default/eta_mean"].dtype == np.dtype("float32")
        assert handle["batches/default/qc/0/carrier_amplitude"].dtype == np.dtype("float32")
        assert handle["batches/default/qc/0/valid_mask"].dtype == np.dtype(bool)
        np.testing.assert_allclose(handle["batches/default/frames/0"][:], eta, rtol=1e-7)
