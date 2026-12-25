"""Scene routing, scene creation and editing, and visualization settings.

The coordinator reads and updates the main window's widgets and state directly
through its parent.
"""

from __future__ import annotations

import datetime
import json
import re
import sys
import uuid
from pathlib import Path

from PyQt6.QtCore import QObject, QProcess, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QMessageBox


def reveal_in_file_browser(path: Path) -> None:
    """Open the folder of ``path`` in the file browser, with the file selected if possible."""
    if sys.platform == "darwin":
        QProcess.startDetached("open", ["-R", str(path)])
    elif sys.platform == "win32":
        QProcess.startDetached("explorer", ["/select,", str(path)])
    else:
        folder = path if path.is_dir() else path.parent
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class _RunQcWorker(QThread):
    """Compute and cache a run-level QC summary off the GUI thread."""

    result_ready = pyqtSignal(str, object)  # run_id, summary dict
    failed = pyqtSignal(str, str)  # run_id, error message

    def __init__(self, project_path: Path, run_id: str) -> None:
        super().__init__()
        self._project_path = project_path
        self._run_id = str(run_id)

    def run(self) -> None:
        try:
            if self.isInterruptionRequested():
                return
            from openfcd.io.result import HDF5ResultStore
            from openfcd.pipeline.qc import eta_noise_summary

            h5_path = self._project_path / "runs" / self._run_id / "results.h5"
            if not h5_path.exists():
                self.failed.emit(self._run_id, "results.h5 not found")
                return
            store = HDF5ResultStore.open(h5_path, "r")
            try:
                summary = eta_noise_summary(store)
            finally:
                store.close()
            self._write_cache(h5_path, summary)
            if self.isInterruptionRequested():
                return
            self.result_ready.emit(self._run_id, summary)
        except Exception as exc:
            self.failed.emit(self._run_id, str(exc))

    def _write_cache(self, h5_path: Path, summary: dict) -> None:
        from openfcd.io.result import atomic_replace

        cache_path = self._project_path / "runs" / self._run_id / "qc_summary.json"
        stat = h5_path.stat()
        payload = {
            "schema": "openfcd.run_qc_summary.v1",
            "run_id": self._run_id,
            "result_file_size": int(stat.st_size),
            "result_mtime_ns": int(stat.st_mtime_ns),
            "summary": summary,
        }
        tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        atomic_replace(tmp, cache_path)


class SceneCoordinator(QObject):
    """Handle scene routing, scene editing and visualization settings."""

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._main = parent  # MainWindow
        self._qc_worker: _RunQcWorker | None = None

    # Node routing
    def on_node_selected(self, key: str) -> None:
        """Update the properties panel and the central view for the selected node."""
        self._main._properties.show_figure_properties(key)
        self._main._view_router.route(key, {"key": key})

    def handle_image_frame(self, stack, ctx: dict) -> None:
        """Show the selected frame image in the preview."""
        main = self._main
        item = main._sim_tree.currentItem()
        if not item:
            return
        from openfcd.gui.panels.sim_tree import ROLE_DATA

        idx = item.data(0, ROLE_DATA)
        if idx is None or not (0 <= idx < len(main._frames)):
            return

        self._leave_scene()
        main._current_frame_idx = idx
        main._selected_reference_path = None
        fpath = main._frames[idx]
        panel = main._properties.image_properties_panel
        panel.set_reference_preview(False)
        # A cached image is shown at once and replaces this placeholder.
        panel.set_frame_info(fpath.name, "loading…", idx, len(main._frames))
        main._preview.set_image_async(fpath)
        if hasattr(main, "_prefetch_neighbor_frames"):
            main._prefetch_neighbor_frames(idx)
        stack.setCurrentWidget(main._preview)
        main._preview.restore_full_slider(len(main._frames))
        main._preview.set_slider_value(idx)

        if main._run_eta_frames is not None or main._run_eta_mean is not None:
            main._toolbar.set_preview_available(True)

    def on_preview_image_displayed(self, key: str, width: int, height: int) -> None:
        """Update the properties panel and overlays once an image has loaded.

        ``key`` is the image path; images that are no longer selected are ignored.
        """
        main = self._main
        if main._selected_reference_path is not None:
            if key == str(main._selected_reference_path):
                self._apply_reference_image_state(main._selected_reference_path, (width, height))
            return
        idx = main._current_frame_idx
        if not (0 <= idx < len(main._frames)):
            return
        fpath = main._frames[idx]
        if key != str(fpath):
            return
        self._apply_image_frame_state(idx, (width, height))
        main._reapply_run_eta()

    def _apply_image_frame_state(self, idx: int, image_size: tuple[int, int]) -> None:
        main = self._main
        fpath = main._frames[idx]
        size_str = f"{image_size[0]}×{image_size[1]}"
        panel = main._properties.image_properties_panel
        panel.set_reference_preview(False)
        panel.set_frame_info(fpath.name, size_str, idx, len(main._frames))
        main._preview.clear_overlays()
        if main._session.has_project:
            ann = main._session.annotation
            roi = ann.roi
            if not roi.is_empty:
                main._preview.show_roi(int(roi.y), int(roi.x), int(roi.height), int(roi.width))
                panel.set_roi(int(roi.x), int(roi.y), int(roi.width), int(roi.height))
            else:
                panel.set_roi(0, 0, 0, 0)

            panel._dilate_spin.blockSignals(True)
            panel._dilate_spin.setValue(ann.dilate_cells)
            panel._dilate_spin.blockSignals(False)
            # The async image callback runs after the initial tree-selection
            # refresh. Re-resolve the overlay here so that a candidate or active
            # Auto Mask stored in HDF5 is not replaced by the polygon in
            # default.json.
            main._refresh_current_annotation_overlay()
        else:
            panel.set_mask_status("Not set")

    def handle_reference_image(self, stack, ctx: dict) -> None:
        """Show a reference image and clear the current frame selection."""
        main = self._main
        item = main._sim_tree.currentItem()
        if not item:
            return
        from openfcd.gui.panels.sim_tree import ROLE_DATA

        data = item.data(0, ROLE_DATA) or {}
        path = Path(str(data.get("path", "")))
        if not path.is_file():
            return

        self._leave_scene()
        main._current_frame_idx = -1
        main._selected_reference_path = path
        panel = main._properties.image_properties_panel
        panel.set_reference_preview(True)
        panel.set_reference_info(path.name, "loading…", str(data.get("kind", "reference")))
        main._preview.set_image_async(path)
        stack.setCurrentWidget(main._preview)
        main._toolbar.set_preview_available(False)

    def _apply_reference_image_state(self, path: Path, image_size: tuple[int, int]) -> None:
        main = self._main
        item = main._sim_tree.currentItem()
        from openfcd.gui.panels.sim_tree import ROLE_DATA

        data = item.data(0, ROLE_DATA) if item is not None else {}
        data = data or {}
        size_str = f"{image_size[0]}×{image_size[1]}"
        panel = main._properties.image_properties_panel
        panel.set_reference_preview(True)
        panel.set_reference_info(path.name, size_str, str(data.get("kind", "reference")))
        main._preview.clear_overlays()
        panel.set_roi(0, 0, 0, 0)
        panel.set_mask_status("Reference candidate")

    def handle_images(self, stack, ctx: dict) -> None:
        """Show the start page for the image-folder node."""
        main = self._main
        self._leave_scene()
        self.show_start_page()
        main._preview.restore_full_slider(len(main._frames))
        if main._run_eta_frames is not None or main._run_eta_mean is not None:
            main._toolbar.set_preview_available(True)

    def show_start_page(self) -> None:
        """Show the text page with a hint on what to do next."""
        main = self._main
        if not main._session.has_project:
            text = "Open or create a project to get started."
        elif not main._frames:
            text = "No image in the project folder matches the filename pattern."
        else:
            text = "Select a frame, run or scene in the project tree."
        main._welcome.setText(text)
        main._center_stack.setCurrentWidget(main._welcome)

    def _leave_scene(self) -> None:
        """Remember the slider position of the shown scene, which is about to be replaced."""
        self.remember_slider_position("")
        self._main._current_scene_id = None

    def handle_run_item(self, stack, ctx: dict) -> None:
        """Show run metadata without reading η arrays."""
        main = self._main
        self._leave_scene()
        item = main._sim_tree.currentItem()
        if item is None:
            stack.setCurrentIndex(0)
            return
        from openfcd.gui.panels.sim_tree import ROLE_DATA

        run_id = str(item.data(0, ROLE_DATA) or "")
        if not run_id or not main._session.has_project:
            stack.setCurrentIndex(0)
            return

        summary = self._run_summary(run_id)
        panel = main._properties.run_summary_panel
        panel.set_run_info(
            summary["status"],
            summary["frames"],
            summary["duration"],
            summary["fingerprint"],
        )
        cached = self._load_cached_qc_summary(run_id)
        if cached is not None:
            panel.set_qc_summary(cached, cached=True)
        main._toolbar.set_preview_available(False)
        main._welcome.setText(summary["center_text"])
        stack.setCurrentIndex(0)
        main._status_bar.set_items(["Ready", summary["status_line"]])

    def on_qc_summary_requested(self) -> None:
        main = self._main
        run_id = self._current_run_id()
        if not run_id or not main._session.has_project or main._session.project_path is None:
            return
        if self._qc_worker is not None and self._qc_worker.isRunning():
            return

        panel = main._properties.run_summary_panel
        panel.set_qc_running()
        main._status_bar.set_items(["Working", f"QC summary: {run_id}"])
        worker = _RunQcWorker(main._session.project_path, run_id)
        self._qc_worker = worker
        worker.result_ready.connect(self._on_qc_summary_ready)
        worker.failed.connect(self._on_qc_summary_failed)
        worker.finished.connect(lambda worker=worker: self._on_qc_worker_finished(worker))
        worker.start()

    def on_view_run_eta_requested(self) -> None:
        self._select_scene_for_current_run("eta_map")

    def on_view_run_eta_samples_requested(self) -> None:
        self._open_sample_eta_scene_for_current_run()

    def on_view_run_rms_requested(self) -> None:
        self._select_scene_for_current_run("rms")

    def _select_scene_for_current_run(self, scene_type: str) -> None:
        main = self._main
        run_id = self._current_run_id()
        if not run_id or not main._session.has_project:
            return
        spec = self._scene_for_run(run_id, scene_type)
        if spec is None:
            main._status_bar.set_items(
                [
                    "Ready",
                    f"No {scene_type} scene for run {run_id}",
                ]
            )
            return
        self._select_scene_spec(spec)
        main._status_bar.set_items(["Ready", f"Showing results: {spec.name}"])

    def _open_sample_eta_scene_for_current_run(self) -> None:
        main = self._main
        run_id = self._current_run_id()
        project_path = main._session.project_path
        if not run_id or not main._session.has_project or project_path is None:
            return

        scene_id = self._sample_eta_scene_id(run_id)
        spec = next((s for s in main._session.scenes if s.id == scene_id), None)
        if spec is None:
            frame_indices = self._sampled_frame_indices(project_path, run_id)
            if not frame_indices:
                main._status_bar.set_items(
                    [
                        "Ready",
                        f"No η result frames for run {run_id}",
                    ]
                )
                return
            from openfcd.io.scene import SceneSpec, SceneType

            spec = SceneSpec(
                id=scene_id,
                name=f"η Samples — {run_id}",
                type=SceneType.ETA_MAP,
                frame_indices=frame_indices,
                created_at=datetime.datetime.now(datetime.UTC).isoformat(),
                run_id=run_id,
            )
            main._session.add_scene(spec)
            main._session.save()
            main._sim_tree.populate_scenes(main._session.scenes)
        self._select_scene_spec(spec)
        main._status_bar.set_items(
            [
                "Ready",
                f"Showing sampled η: {spec.name} ({len(spec.frame_indices)} frames)",
            ]
        )

    def _select_scene_spec(self, spec) -> None:
        main = self._main
        if not hasattr(main._sim_tree, "find_scene_item"):
            return
        item = main._sim_tree.find_scene_item(spec.id)
        if item is None:
            return
        was_blocked = main._sim_tree.blockSignals(True)
        try:
            main._sim_tree.setCurrentItem(item)
        finally:
            main._sim_tree.blockSignals(was_blocked)
        self.on_node_selected("scene_item")

    def reload_shown_scene(self) -> bool:
        """Read the shown scene again after its run was recomputed or deleted.

        Returns False if no scene is shown.
        """
        main = self._main
        if main.__dict__.get("_current_scene_id") is None:
            return False
        self.on_node_selected("scene_item")
        return True

    @staticmethod
    def _sample_eta_scene_id(run_id: str) -> str:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(run_id)).strip("-_.")
        return f"sample-eta-{safe or 'run'}"

    @classmethod
    def _sampled_frame_indices(
        cls,
        project_path: Path,
        run_id: str,
        *,
        limit: int = 24,
    ) -> list[int]:
        h5_path = project_path / "runs" / run_id / "results.h5"
        if not h5_path.exists():
            return []
        from openfcd.io.result import HDF5ResultStore

        store = None
        try:
            store = HDF5ResultStore.open(h5_path, "r")
            batches = store.list_batches()
            if not batches:
                return []
            return cls._uniform_sample(store.list_frames(batches[0]), limit=limit)
        except Exception:
            return []
        finally:
            if store is not None:
                store.close()

    @staticmethod
    def _uniform_sample(frame_indices: list[int], *, limit: int) -> list[int]:
        frames = sorted(dict.fromkeys(int(i) for i in frame_indices))
        if limit <= 0 or len(frames) <= limit:
            return frames
        n = len(frames)
        positions = [round(i * (n - 1) / (limit - 1)) for i in range(limit)]
        return [frames[i] for i in positions]

    def _scene_for_run(self, run_id: str, scene_type: str):
        for spec in self._main._session.scenes:
            kind = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
            if kind == scene_type and str(spec.run_id or "") == str(run_id):
                return spec
        for spec in self._main._session.scenes:
            kind = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
            if kind == scene_type and not spec.run_id:
                return spec
        return None

    def _current_run_id(self) -> str | None:
        main = self._main
        item = main._sim_tree.currentItem()
        if item is None:
            return None
        from openfcd.gui.panels.sim_tree import ROLE_DATA, ROLE_NODE_TYPE, NodeType

        if item.data(0, ROLE_NODE_TYPE) != NodeType.RUN_ITEM:
            return None
        run_id = str(item.data(0, ROLE_DATA) or "")
        return run_id or None

    def _on_qc_summary_ready(self, run_id: str, summary: dict) -> None:
        if self._current_run_id() != run_id:
            return
        main = self._main
        main._properties.run_summary_panel.set_qc_summary(summary)
        sampled = "sampled" if summary.get("sampled") else "exact"
        main._status_bar.set_items(
            [
                "Ready",
                f"QC summary: {run_id}, {sampled}, {summary.get('valid_frame_count', 0)} frames",
            ]
        )

    def _on_qc_summary_failed(self, run_id: str, message: str) -> None:
        if self._current_run_id() != run_id:
            return
        main = self._main
        main._properties.run_summary_panel.set_qc_error(message)
        main._status_bar.set_items(["Error", f"QC summary failed: {message}"])

    def stop_qc_summary(self, *, wait_msec: int) -> None:
        """Wait up to ``wait_msec`` for a running QC summary and drop its result."""
        if self._qc_worker is not None:
            self._qc_worker.requestInterruption()
            self._qc_worker.wait(wait_msec)

    def _on_qc_worker_finished(self, worker: _RunQcWorker) -> None:
        if self._qc_worker is worker:
            self._qc_worker = None

    def _load_cached_qc_summary(self, run_id: str) -> dict | None:
        main = self._main
        project_path = main._session.project_path
        if project_path is None:
            return None
        run_dir = project_path / "runs" / run_id
        h5_path = run_dir / "results.h5"
        cache_path = run_dir / "qc_summary.json"
        if not h5_path.exists() or not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            if payload.get("schema") != "openfcd.run_qc_summary.v1":
                return None
            stat = h5_path.stat()
            if int(payload.get("result_file_size", -1)) != int(stat.st_size):
                return None
            if int(payload.get("result_mtime_ns", -1)) != int(stat.st_mtime_ns):
                return None
            summary = payload.get("summary")
            return summary if isinstance(summary, dict) else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None

    def remember_slider_position(self, next_scene_id: str) -> None:
        """Keep the slider position of the scene shown before switching to another."""
        main = self._main
        if main._current_scene_id and main._current_scene_id != next_scene_id:
            position = main._scene_container.current_slider_value()
            if position is not None:
                main._scene_slider_pos[main._current_scene_id] = position

    def handle_scene_item(self, stack, ctx: dict) -> None:
        """Show the selected scene at its last slider position."""
        main = self._main
        from openfcd.gui.panels.sim_tree import ROLE_DATA

        main._toolbar.set_preview_available(False)

        item = main._sim_tree.currentItem()
        if item is None:
            stack.setCurrentIndex(0)
            return

        scene_id: str | None = item.data(0, ROLE_DATA)
        if not scene_id or not main._session.has_project:
            stack.setCurrentIndex(0)
            return

        self.remember_slider_position(scene_id)
        main._current_scene_id = scene_id
        spec = next((s for s in main._session.scenes if s.id == scene_id), None)
        main._scene_container.show_scene(
            spec,
            main._session.project_path,
            main._scene_slider_pos.get(scene_id),
        )
        stack.setCurrentWidget(main._scene_container)
        if spec is not None:
            self.sync_viz_panel(spec)
            main._status_bar.set_items(["Ready", f"Scene: {spec.name}"])

    def _run_summary(self, run_id: str) -> dict[str, str]:
        main = self._main
        manifest = {}
        if main._session.store is not None:
            for item in main._session.store.list_runs():
                candidate = str(item.get("run_id") or item.get("id") or "")
                if candidate == run_id:
                    manifest = dict(item)
                    break

        project_path = main._session.project_path
        h5_path = project_path / "runs" / run_id / "results.h5" if project_path else None
        frame_count = None
        result_size = "missing"
        if h5_path is not None and h5_path.exists():
            result_size = self._format_bytes(h5_path.stat().st_size)
            frame_count = self._result_frame_count(h5_path)

        raw_status = str(
            manifest.get("status", "done" if h5_path and h5_path.exists() else "missing")
        )
        status = raw_status or "unknown"
        frames = str(frame_count) if frame_count is not None else str(manifest.get("frames", "—"))
        duration = self._format_duration(manifest)
        fingerprint = str(
            manifest.get("config_fingerprint", manifest.get("fingerprint", "—")) or "—"
        )
        backend = str(manifest.get("execution_backend", "—") or "—")
        storage = self._storage_label(manifest)
        center_lines = [
            f"Run: {run_id}",
            f"Status: {status}",
            f"Frames: {frames}",
            f"Result file: {result_size}",
            f"Backend: {backend}",
            f"Storage: {storage}",
        ]
        return {
            "status": status,
            "frames": frames,
            "duration": duration,
            "fingerprint": fingerprint,
            "center_text": "\n".join(center_lines),
            "status_line": f"Run {run_id}: {status}, {frames} frames, {result_size}",
        }

    @staticmethod
    def _format_bytes(size: int) -> str:
        value = float(size)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if value < 1024.0 or unit == "TB":
                return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
            value /= 1024.0
        return f"{size} B"

    @staticmethod
    def _format_duration(manifest: dict) -> str:
        for key in ("duration_s", "elapsed_s", "runtime_s", "seconds"):
            if key in manifest:
                try:
                    seconds = float(manifest[key])
                except (TypeError, ValueError):
                    continue
                if seconds < 60:
                    return f"{seconds:.1f} s"
                minutes, sec = divmod(seconds, 60.0)
                if minutes < 60:
                    return f"{int(minutes)}m {sec:.0f}s"
                hours, minute = divmod(minutes, 60.0)
                return f"{int(hours)}h {int(minute)}m"
        return "—"

    @staticmethod
    def _storage_label(manifest: dict) -> str:
        dtype = str(manifest.get("result_storage_dtype", "—") or "—")
        compression = str(manifest.get("result_storage_compression", "none") or "none")
        level = manifest.get("result_storage_compression_level")
        if compression == "none" or level in (None, "", 0, "0"):
            return f"{dtype}, {compression}"
        return f"{dtype}, {compression}-{level}"

    @staticmethod
    def _result_frame_count(h5_path: Path) -> int | None:
        from openfcd.io.result import HDF5ResultStore

        store = None
        try:
            store = HDF5ResultStore.open(h5_path, "r")
            batches = store.list_batches()
            if not batches:
                return 0
            return len(store.list_frames(batches[0]))
        except Exception:
            return None
        finally:
            if store is not None:
                store.close()

    # Scene creation, deletion and duplication
    def on_new_scene_requested(self, scene_type: str) -> None:
        """Create a scene from frames picked by the user and show it.

        Requires loaded frames and at least one run.
        """
        main = self._main
        if not main._session.has_project:
            return
        if not main._frames:
            QMessageBox.information(
                main, "No Frames", "Open a project that contains image frames first."
            )
            return

        from openfcd.gui.controllers.run_result_loader import has_results, latest_run_with_results
        from openfcd.gui.dialogs.frame_picker import FramePickerDialog

        project_path = main._session.project_path
        run_id = main._session.last_run_id
        if not has_results(project_path, run_id):
            run_id = latest_run_with_results(project_path)
        if run_id is None:
            QMessageBox.information(
                main,
                "Run First",
                "Run the computation before you create a scene.",
            )
            return

        proj = main._session.project if main._session.has_project else None
        excluded = set(proj.data.disabled_frame_indices) if proj else set()
        if proj and proj.reference.source:
            for i, f in enumerate(main._frames):
                if f.name == proj.reference.source:
                    excluded.add(i)
                    break
        preselected = [i for i in range(len(main._frames)) if i not in excluded]
        dialog = FramePickerDialog(
            main,
            frames=main._frames,
            preselected=preselected,
            disabled=sorted(excluded),
        )
        if dialog.exec() != FramePickerDialog.DialogCode.Accepted:
            return

        indices = dialog.selected_indices()
        if not indices:
            return

        from openfcd.io.scene import SceneSpec, SceneType

        type_map = {
            "eta_map": SceneType.ETA_MAP,
            "profile": SceneType.PROFILE,
            "rms": SceneType.RMS,
        }
        name_map = {"eta_map": "η Map", "profile": "Profile", "rms": "RMS"}

        spec = SceneSpec(
            id=str(uuid.uuid4())[:8],
            name=f"{name_map.get(scene_type, scene_type)} {len(main._session.scenes) + 1}",
            type=type_map.get(scene_type, SceneType.ETA_MAP),
            frame_indices=indices,
            created_at=datetime.datetime.now(datetime.UTC).isoformat(),
            run_id=run_id,
        )
        main._session.add_scene(spec)
        main._sim_tree.populate_scenes(main._session.scenes)
        self._select_scene_spec(spec)
        main._status_bar.set_items(["Ready", f"Scene created: {spec.name}"])

    def on_delete_scene_requested(self, scene_id: str) -> None:
        main = self._main
        reply = QMessageBox.question(
            main,
            "Delete Scene",
            "Delete this scene? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            main._session.remove_scene(scene_id)
            main._sim_tree.populate_scenes(main._session.scenes)
            main._scene_slider_pos.pop(scene_id, None)
            if main._current_scene_id == scene_id:
                main._current_scene_id = None
                main._properties.show_figure_properties("scenes")
                self.show_start_page()
            main._status_bar.set_items(["Ready", "Scene deleted"])

    def on_duplicate_scene_requested(self, scene_id: str) -> None:
        main = self._main
        from openfcd.io.scene import SceneSpec

        for spec in main._session.scenes:
            if spec.id == scene_id:
                new_spec = SceneSpec(
                    id=str(uuid.uuid4())[:8],
                    name=f"{spec.name} (copy)",
                    type=spec.type,
                    frame_indices=list(spec.frame_indices),
                    viz_params=dict(spec.viz_params),
                    profile_lines=spec.profile_lines,
                    created_at=datetime.datetime.now(datetime.UTC).isoformat(),
                    run_id=spec.run_id,
                )
                main._session.add_scene(new_spec)
                main._sim_tree.populate_scenes(main._session.scenes)
                self._select_scene_spec(new_spec)
                main._status_bar.set_items(["Ready", f"Duplicated: {new_spec.name}"])
                return

    def on_reveal_scene(self, scene_id: str) -> None:
        """Show the scene's JSON file, or the scenes folder if there is none, in the file browser."""
        project_path = self._main._session.project_path
        if project_path is None:
            return
        scenes_dir = project_path / "scenes"
        scene_file = scenes_dir / f"{scene_id}.json"
        reveal_in_file_browser(scene_file if scene_file.exists() else scenes_dir)

    # Scene state helpers
    def current_scene_spec(self):
        main = self._main
        if not main._current_scene_id:
            return None
        return next(
            (s for s in main._session.scenes if s.id == main._current_scene_id),
            None,
        )

    def persist_scene(self, spec) -> None:
        """Save the scene to the project and reselect it in the tree."""
        main = self._main
        main._session.update_scene(spec)
        main._session.save()
        main._sim_tree.populate_scenes(main._session.scenes)
        if "_properties" in main.__dict__ and hasattr(main._properties, "show_figure_properties"):
            main._properties.show_figure_properties("scene_item")
        if spec is not None and hasattr(main._sim_tree, "find_scene_item"):
            item = main._sim_tree.find_scene_item(spec.id)
            if item is not None:
                if hasattr(main._sim_tree, "blockSignals"):
                    main._sim_tree.blockSignals(True)
                if hasattr(main._sim_tree, "setCurrentItem"):
                    main._sim_tree.setCurrentItem(item)
                if hasattr(main._sim_tree, "blockSignals"):
                    main._sim_tree.blockSignals(False)
                main._current_scene_id = spec.id
                if "_properties" in main.__dict__:
                    self.sync_viz_panel(spec)

    def on_scene_changed(self, spec) -> None:
        main = self._main
        main._current_scene_id = spec.id
        self.persist_scene(spec)
        main._status_bar.set_items(["Ready", f"Scene updated: {spec.name}"])

    def sync_viz_panel(self, spec) -> None:
        main = self._main
        panel = main._properties.viz_settings_panel
        scene_type = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
        panel.load_viz_params(scene_type, spec.viz_params or {})

    def on_viz_apply(self, params: dict) -> None:
        main = self._main
        spec = self.current_scene_spec()
        if spec is None:
            return
        updated = spec.model_copy(update={"viz_params": dict(params)})
        self.persist_scene(updated)
        main._scene_container.apply_viz(params)
        if "_center_stack" in main.__dict__:
            main._center_stack.setCurrentWidget(main._scene_container)
        main._status_bar.set_items(["Ready", f"Visualization updated: {updated.name}"])

    def on_viz_reset(self) -> None:
        main = self._main
        spec = self.current_scene_spec()
        if spec is None:
            return
        from openfcd.gui.scenes.viz_defaults import scene_defaults

        scene_type = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
        params = scene_defaults(scene_type)
        main._properties.viz_settings_panel.load_viz_params(scene_type, params)
        self.on_viz_apply(params)
