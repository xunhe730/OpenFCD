"""Writing a QC figure does not change the matplotlib backend of the process."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from openfcd.io.annotation import PolygonData
from openfcd.io.result import HDF5ResultStore
from openfcd.io.store import FileSessionStore
from tests.checkerboard_project import write_checkerboard_project

SCRIPT = """
import sys
from pathlib import Path
import matplotlib
matplotlib.use("svg")
from openfcd.io.result import HDF5ResultStore
from openfcd.pipeline.auto_mask_review import render_auto_mask_review
from openfcd.pipeline.qc import save_qc_summary_figure

folder = Path(sys.argv[1])
with HDF5ResultStore.open(folder / "r.h5", "r") as store:
    save_qc_summary_figure(store, "default", 0, folder / "qc.png")
render_auto_mask_review(folder / "project.ofcd", output=folder / "review.png")
print(matplotlib.rcParams["backend"], "matplotlib.pyplot" in sys.modules)
"""


def test_qc_figures_do_not_touch_pyplot(tmp_path: Path) -> None:
    project_dir = write_checkerboard_project(tmp_path)
    store = FileSessionStore.open(project_dir)
    outline = [[50, 60], [50, 90], [70, 90], [70, 60]]
    store.annotation.frame_polygons["frame_000.png"] = [PolygonData(vertices=outline, label="body")]
    store.save()
    with HDF5ResultStore.open(tmp_path / "r.h5", "w") as results:
        results.write_frame("default", 0, np.ones((8, 8)), {"status": "ok"})

    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(tmp_path)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["svg", "False"]
    assert (tmp_path / "qc.png").stat().st_size > 0
    assert (tmp_path / "review.png").stat().st_size > 0
