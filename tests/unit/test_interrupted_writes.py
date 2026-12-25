"""Results and annotations survive a second writer and a failed write."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openfcd.io import annotation as annotation_io
from openfcd.io.annotation import AnnotationSchema
from openfcd.io.result import HDF5ResultStore

_WRITER = """
import sys, h5py
f = h5py.File(sys.argv[1], "w")
f["data"] = 1
f.flush()
print("ready", flush=True)
sys.stdin.read()
"""


def test_a_second_run_does_not_destroy_the_first(tmp_path: Path) -> None:
    tmp = tmp_path / "results.h5.tmp"
    writer = subprocess.Popen(
        [sys.executable, "-c", _WRITER, str(tmp)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert writer.stdout.readline() == "ready\n"
        size = tmp.stat().st_size
        with pytest.raises(RuntimeError, match="Another process is writing .*results.h5$"):
            HDF5ResultStore.open(tmp_path / "results.h5", mode="w")
        assert tmp.stat().st_size == size
    finally:
        writer.communicate("")


def test_leftover_of_an_interrupted_run_is_replaced(tmp_path: Path) -> None:
    (tmp_path / "results.h5.tmp").write_bytes(b"incomplete")
    store = HDF5ResultStore.open(tmp_path / "results.h5", mode="w")
    store.write_frame("default", 0, np.zeros((2, 2)), {})
    store.close()
    assert (tmp_path / "results.h5").is_file()


def test_failed_annotation_write_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "default.json"
    annotation_io.save(path, AnnotationSchema())
    before = path.read_bytes()

    def disk_full(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", disk_full)
    with pytest.raises(OSError, match="disk full"):
        annotation_io.save(path, AnnotationSchema())
    assert path.read_bytes() == before
