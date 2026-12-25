"""Subprocess entry point for rendered scene exports.

The GUI runs this module in a child process so that HDF5 reads, Matplotlib font
caching and rendering never block the Qt event loop, and so that pyplot is not
used from a Qt worker thread.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace


def render_scene_export(request: dict) -> None:
    """Render one registered figure to disk.

    ``request`` holds ``project_path``, ``run_id``, ``figure_id``, ``path`` and
    optional ``viz_params``. The first batch of the run is rendered.
    """
    import importlib

    import matplotlib.pyplot as plt

    from openfcd.core.figures import RENDERERS
    from openfcd.io.result import HDF5ResultStore

    importlib.import_module("openfcd.gui.renderers")  # registers the built-in renderers

    project_path = Path(request["project_path"])
    run_id = str(request["run_id"])
    figure_id = str(request["figure_id"])
    output_path = Path(request["path"])
    viz_params = dict(request.get("viz_params") or {})

    results_path = project_path / "runs" / run_id / "results.h5"
    renderer = RENDERERS[figure_id]
    with HDF5ResultStore.open(results_path, "r") as results:
        batches = results.list_batches()
        if not batches:
            raise RuntimeError("No batches in results.h5")
        viz = SimpleNamespace(**viz_params)
        fig = renderer.render(results, batches[0], viz)
        try:
            fig.savefig(
                output_path,
                dpi=getattr(viz, "dpi", 150),
                bbox_inches="tight",
            )
        finally:
            plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print(
            "usage: python -m openfcd.gui.controllers.scene_export_worker <request.json>",
            file=sys.stderr,
        )
        return 2
    request_path = Path(args[0])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    try:
        render_scene_export(request)
    except Exception as exc:
        # The GUI shows stderr to the user, so report the reason without a traceback.
        print(str(exc) or type(exc).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
