"""PNG and rendered-figure export for the main window.

The controller reads the main window's attributes directly through its parent.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QFileDialog, QMessageBox

from openfcd.gui.controllers.run_result_loader import latest_run_with_results


def figure_id_for_scene(spec) -> str | None:
    """Return the renderer registry key for a ``SceneSpec``, or None."""
    from openfcd.io.scene import SceneType

    mapping = {
        SceneType.ETA_MAP: "eta_heatmap",
        SceneType.PROFILE: "wavelength_profile",
        SceneType.RMS: "rms_map",
    }
    return mapping.get(spec.type)


class _SceneExportWorker(QThread):
    """Render and save one scene in a child process."""

    export_finished = pyqtSignal(str, str)  # path, error (empty on success)

    def __init__(
        self,
        *,
        project_path: Path,
        run_id: str,
        figure_id: str,
        path: Path,
        viz_params: dict,
    ) -> None:
        super().__init__()
        self._project_path = Path(project_path)
        self._run_id = run_id
        self._figure_id = figure_id
        self._path = Path(path)
        self._viz_params = dict(viz_params)

    def run(self) -> None:
        request_path = None
        try:
            fd, request_path = tempfile.mkstemp(prefix="openfcd-export-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "project_path": str(self._project_path),
                        "run_id": self._run_id,
                        "figure_id": self._figure_id,
                        "path": str(self._path),
                        "viz_params": self._viz_params,
                    },
                    f,
                )
            env = os.environ.copy()
            env.setdefault(
                "MPLCONFIGDIR",
                str(Path(tempfile.gettempdir()) / "openfcd-matplotlib"),
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "openfcd.gui.controllers.scene_export_worker",
                    request_path,
                ],
                capture_output=True,
                text=True,
                env=env,
                check=False,
            )
            if completed.returncode != 0:
                error = completed.stderr.strip() or completed.stdout.strip()
                raise RuntimeError(error or f"scene export failed with {completed.returncode}")
            self.export_finished.emit(str(self._path), "")
        except Exception as exc:
            self.export_finished.emit(str(self._path), str(exc))
        finally:
            if request_path:
                try:
                    Path(request_path).unlink(missing_ok=True)
                except Exception:
                    pass


class _ImageSaveWorker(QThread):
    """Save a QImage as PNG off the GUI thread."""

    save_finished = pyqtSignal(str, str)  # path, error (empty on success)

    def __init__(self, image: QImage, path: Path) -> None:
        super().__init__()
        self._image = QImage(image)
        self._path = Path(path)

    def run(self) -> None:
        try:
            ok = self._image.save(str(self._path), "PNG")
            if not ok:
                raise RuntimeError(f"Could not save PNG to: {self._path}")
            self.save_finished.emit(str(self._path), "")
        except Exception as exc:
            self.save_finished.emit(str(self._path), str(exc))


class ExportController(QObject):
    """Run the PNG and rendered-figure exports of the main window."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._main = parent
        self._export_worker: _SceneExportWorker | None = None
        self._view_export_worker: _ImageSaveWorker | None = None

    def wait_for_exports(self, *, wait_msec: int) -> None:
        """Wait up to ``wait_msec`` for each running export to write its file."""
        for worker in (self._export_worker, self._view_export_worker):
            if worker is not None:
                worker.wait(wait_msec)

    def _ask_save_path(self, default_name: str, fmt: str) -> Path | None:
        """Ask for a file to export to; the name returned ends with ``.fmt``."""
        main = self._main
        start_dir = main._prefs.last_export_dir or main._prefs.last_project_dir or str(Path.home())
        name, _ = QFileDialog.getSaveFileName(
            main,
            f"Export {fmt.upper()}",
            str(Path(start_dir) / default_name),
            f"{fmt.upper()} files (*.{fmt})",
        )
        if not name:
            return None
        path = Path(name)
        if path.suffix.lower() != f".{fmt}":
            path = path.with_name(f"{path.name}.{fmt}")
            # The dialog asked only about the name without the extension.
            if path.exists() and (
                QMessageBox.question(main, "Replace File?", f"{path.name} exists. Replace it?")
                != QMessageBox.StandardButton.Yes
            ):
                return None
        main._prefs.last_export_dir = str(path.parent)
        return path

    def export_current_view_png(self) -> None:
        """Save a screen grab of the visible central widget as PNG."""
        main = self._main
        project_name = (
            main._session.project_path.name.replace(".ofcd", "")
            if main._session.project_path
            else "openfcd"
        )
        scene_name = "view"
        if main._current_scene_id:
            for spec in main._session.scenes:
                if spec.id == main._current_scene_id:
                    scene_name = spec.name.replace(" ", "_")
                    break
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self._ask_save_path(f"{project_name}_{scene_name}_{ts}.png", "png")
        if path is None:
            return
        current = main._center_stack.currentWidget()
        if current is None:
            return
        if self._view_export_worker is not None:
            QMessageBox.warning(main, "Export Failed", "Another view export is already running.")
            return
        pixmap = current.grab()
        self._start_view_export_worker(pixmap.toImage(), path)

    def _start_view_export_worker(self, image: QImage, path: Path) -> None:
        main = self._main
        worker = _ImageSaveWorker(image, path)
        self._view_export_worker = worker
        main._status_bar.set_items(["Exporting", path.name])
        worker.save_finished.connect(self._on_view_export_finished)
        worker.finished.connect(lambda worker=worker: self._on_view_export_worker_done(worker))
        worker.start()

    def _on_view_export_worker_done(self, worker: _ImageSaveWorker) -> None:
        if worker is self._view_export_worker:
            self._view_export_worker = None
        worker.deleteLater()

    def _on_view_export_finished(self, path: str, error: str) -> None:
        main = self._main
        if error:
            QMessageBox.warning(main, "Export Failed", error)
            main._status_bar.set_items(["Export failed", Path(path).name])
            return
        main._status_bar.set_items(["Exported", Path(path).name])

    def export_current_scene_rendered(self, fmt: str = "png") -> None:
        """Export the selected scene through its registered renderer.

        Without a selected scene or open project, save the current view as PNG.
        """
        main = self._main
        spec = main._scene_coord.current_scene_spec()
        if spec is None or not main._session.project_path:
            self.export_current_view_png()
            return
        figure_id = figure_id_for_scene(spec)
        if figure_id is None:
            QMessageBox.warning(main, "Export Failed", "No renderer for this scene type.")
            return

        path = self._ask_save_path(f"{spec.name.replace(' ', '_')}.{fmt}", fmt)
        if path is None:
            return
        if self._export_worker is not None:
            QMessageBox.warning(main, "Export Failed", "Another scene export is already running.")
            return
        try:
            run_id = self._resolve_run_id(spec)
            if run_id is None:
                raise RuntimeError("There are no results to export. Run the computation first.")
            viz_params = dict(spec.viz_params or {})
            if hasattr(main._scene_container, "export_context"):
                viz_params.update(main._scene_container.export_context())
            viz_params["layout_mode"] = "export"
            self._start_scene_export_worker(
                spec=spec,
                run_id=run_id,
                figure_id=figure_id,
                path=path,
                viz_params=viz_params,
            )
        except Exception as exc:
            QMessageBox.warning(main, "Export Failed", str(exc))

    def _resolve_run_id(self, spec) -> str | None:
        return spec.run_id or latest_run_with_results(self._main._session.project_path)

    def _start_scene_export_worker(
        self,
        *,
        spec,
        run_id: str,
        figure_id: str,
        path: Path,
        viz_params: dict,
    ) -> None:
        main = self._main
        worker = _SceneExportWorker(
            project_path=main._session.project_path,
            run_id=run_id,
            figure_id=figure_id,
            path=path,
            viz_params=viz_params,
        )
        self._export_worker = worker
        main._status_bar.set_items(["Exporting", path.name])
        worker.export_finished.connect(
            lambda out_path, error: self._on_scene_export_finished(spec.id, out_path, error)
        )
        worker.finished.connect(lambda worker=worker: self._on_scene_export_worker_done(worker))
        worker.start()

    def _on_scene_export_worker_done(self, worker: _SceneExportWorker) -> None:
        if worker is self._export_worker:
            self._export_worker = None
        worker.deleteLater()

    def _on_scene_export_finished(self, scene_id: str, path: str, error: str) -> None:
        main = self._main
        if error:
            QMessageBox.warning(main, "Export Failed", error)
            main._status_bar.set_items(["Export failed", Path(path).name])
            return
        main._status_bar.set_items(["Exported", Path(path).name])
        # The scene may have been edited or left since the export started.
        spec = main._scene_coord.current_scene_spec()
        if spec is not None and spec.id == scene_id:
            main._scene_coord.persist_scene(spec)
            main._center_stack.setCurrentWidget(main._scene_container)

    def on_export_scene_png(self, scene_id: str) -> None:
        """Show the scene chosen from the tree context menu and export it as PNG."""
        main = self._main
        main._scene_coord.remember_slider_position(scene_id)
        main._current_scene_id = scene_id
        spec = main._scene_coord.current_scene_spec()
        if spec is not None and main._session.project_path:
            main._scene_container.show_scene(
                spec,
                main._session.project_path,
                main._scene_slider_pos.get(scene_id),
            )
            main._center_stack.setCurrentWidget(main._scene_container)
            main._scene_coord.sync_viz_panel(spec)
        self.export_current_scene_rendered("png")
