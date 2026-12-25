"""Application main window: wires the panels, controllers and scene views together."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from openfcd import __version__
from openfcd.gui import tokens
from openfcd.gui.controllers import RunController, SessionController
from openfcd.gui.controllers.auto_mask_workflow_controller import AutoMaskWorkflowController
from openfcd.gui.controllers.export_controller import ExportController
from openfcd.gui.controllers.image_scale import ImageScale
from openfcd.gui.controllers.run_result_loader import RunResultBundle, RunResultLoader
from openfcd.gui.controllers.scene_coordinator import SceneCoordinator
from openfcd.gui.controllers.single_frame_runner import SingleFrameRunner
from openfcd.gui.controllers.view_router import ViewRouter
from openfcd.gui.icons import get_app_icon
from openfcd.gui.panels import PropertiesPanel, SimTree
from openfcd.gui.panels.sim_tree import ROLE_NODE_TYPE, NodeType
from openfcd.gui.preferences import get_prefs
from openfcd.gui.widgets.preview_widget import AnnotationMode, PreviewWidget
from openfcd.gui.widgets.status_bar import StatusBar
from openfcd.gui.widgets.title_bar import TitleBarWidget
from openfcd.gui.widgets.toolbar import Toolbar
from openfcd.gui.workers.single_frame_worker import SingleFrameWorker
from openfcd.pipeline.frame_polygons import resolve_body_polygon_for_frame
from openfcd.pipeline.scale import body_padding_px, project_scale

# Backwards-compatible alias for code that imports the worker from this module.
_SingleFrameWorker = SingleFrameWorker


def _select_auto_mask_overlay_run(
    workflow: dict,
    active: dict,
    frame_name: str,
) -> str | None:
    """Return the run whose raw mask to overlay, or None if a manual anchor applies."""
    anchors = workflow.get("anchors", {}) or {}
    frames = workflow.get("frames", {}) or {}
    anchor = anchors.get(frame_name, {}) if isinstance(anchors, dict) else {}
    frame = frames.get(frame_name, {}) if isinstance(frames, dict) else {}
    source = None
    if isinstance(anchor, dict):
        source = anchor.get("source")
    if source is None and isinstance(frame, dict):
        source = frame.get("source")
    if source in {"manual_anchor", "manual_override"}:
        return None
    run_id = workflow.get("candidate_run_id") or active.get("run_id")
    return str(run_id) if run_id else None


def _apply_optical_preset(project, preset: str) -> bool:
    """Set the optical preset and its default layers; return False for an unknown preset."""

    valid_presets = {"pattern_below_window", "immersed_pattern", "custom"}
    if preset not in valid_presets:
        return False
    return _apply_optical_preset_with_dimensions(project, preset)


def _apply_optical_preset_with_dimensions(
    project,
    preset: str,
    *,
    glass_thickness_mm: float | None = None,
    fluid_depth_mm: float | None = None,
) -> bool:
    """Set the optical preset, with layer thicknesses in mm.

    Default layers are rebuilt if the preset changes, no layers exist or a
    thickness is given; ``custom`` layers are left alone. Returns False for an
    unknown preset.
    """
    from openfcd.geometry.optical import get_default_layers

    valid_presets = {"pattern_below_window", "immersed_pattern", "custom"}
    if preset not in valid_presets:
        return False

    stack = project.geometry.optical_stack
    preset_changed = stack.preset != preset
    stack.preset = preset
    dimensions_overridden = glass_thickness_mm is not None or fluid_depth_mm is not None

    # Preset-backed stacks should always carry their default layer layout.
    if preset != "custom" and (preset_changed or not stack.layers or dimensions_overridden):
        stack.layers = get_default_layers(
            preset,
            glass_thickness_mm=glass_thickness_mm,
            fluid_depth_mm=fluid_depth_mm,
        )
    return True


def _repair_optical_config(project, session) -> bool:
    """Fill in the missing layers of a preset-backed optical stack.

    Acts only when the preset is not ``custom`` and the layer list is empty,
    and then marks the session dirty. Returns True if a repair was made.
    """
    stack = project.geometry.optical_stack
    if stack.preset != "custom" and not stack.layers:
        if _apply_optical_preset(project, stack.preset):
            session.mark_dirty()
            return True
    return False


def _project_reference_images(project_dir: Path, project) -> list[dict[str, str]]:
    """List the reference images of a project as tree entries, separate from its frames."""
    references: list[dict[str, str]] = []
    built_preview = project_dir / "reference_built.jpg"
    source = str(project.reference.source or "")
    source_stem = Path(source).stem if source else ""
    source_name = Path(source).name if source else ""
    active_id = str(getattr(project.reference, "active_id", "") or "")
    manifest: dict = {}
    manifest_path = project_dir / "reference_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        pass
    ref_id = str(
        manifest.get("reference_id")
        or getattr(project.reference, "build_params", {}).get("source_reference_id")
        or "external reference"
    )
    source_count = manifest.get("source", {}).get("frame_count")
    count_detail = f" · {source_count} frames" if source_count else ""
    label = f"Reference · external mean · {ref_id}{count_detail}"
    tooltip = (
        f"External reference mean\nSource: {ref_id}\nFrames: {source_count or 'unknown'}\n"
        f"Artifact: {built_preview.name}\nThis is not a full-sequence reconstruction."
    )
    build_params = getattr(project.reference, "build_params", None) or {}
    if not manifest and build_params.get("n"):
        # Built from the project's own frames in the frame selection dialog.
        summary = f"{build_params.get('reducer') or 'mean'} of {build_params['n']} frames"
        label = f"Reference · {summary}"
        tooltip = f"Reference image: {summary} of this project\nFile: {built_preview.name}"
    if built_preview.is_file() and (
        getattr(project.reference, "mode", "") == "build" or source_stem == "reference_built"
    ):
        references.append(
            {
                "path": str(built_preview),
                "kind": "synthesized",
                "label": label,
                "tooltip": tooltip,
                "is_current": not active_id and built_preview.name == source_name,
            }
        )

    sample = project_dir / "reference_sample.png"
    if sample.is_file():
        source_frame = str(
            (manifest.get("reference_sample_png") or {}).get("source_frame") or "unknown frame"
        )
        references.append(
            {
                "path": str(sample),
                "kind": "sample",
                "label": f"Reference · external single sample · {ref_id} · {source_frame}",
                "tooltip": (
                    f"One raw frame of the external reference, not a mean or reconstruction.\n"
                    f"Source: {ref_id}\nFrame: {source_frame}\nArtifact: {sample.name}"
                ),
                "is_current": sample.name == source_name,
            }
        )
    # Candidate-library entries join the built/sample pair in the same non-frame
    # tree branch, so frame indices are unaffected.
    known = {Path(item["path"]).resolve() for item in references}
    for candidate in list(getattr(project.reference, "candidates", []) or []):
        from openfcd.core.reference_candidates import candidate_review_status

        artifacts = candidate.get("artifacts", {})
        preview_rel = artifacts.get("preview") or artifacts.get("array")
        if not preview_rel:
            continue
        preview = project_dir / str(preview_rel)
        if not preview.is_file() or preview.resolve() in known:
            continue
        review_status = candidate_review_status(candidate)
        compatibility = str(candidate.get("compatibility", {}).get("status") or "not assessed")
        nodes = list(candidate.get("graph", {}).get("nodes", []) or [])
        source_node = next((item for item in nodes if item.get("kind") == "sources"), {})
        candidate_count = source_node.get("count")
        candidate_count_detail = f" · {candidate_count} frames" if candidate_count else ""
        kind = str(candidate.get("kind", "candidate"))
        kind_label = {
            "masked_mean_reconstructed": "full-sequence masked reconstruction",
            "single": "imported single frame",
            "legacy": "legacy external reference",
        }.get(kind, kind.replace("_", " "))
        candidate_id = str(candidate.get("id", preview.name))
        references.append(
            {
                "path": str(preview),
                "kind": str(candidate.get("kind", "candidate")),
                "label": (
                    f"Reference · {kind_label} · {candidate_id}{candidate_count_detail}"
                    f" · review: {review_status}"
                ),
                "tooltip": (
                    f"Candidate ID: {candidate_id}\nType: {kind_label}\n"
                    f"Source frames: {candidate_count or 'not applicable'}\n"
                    f"Review: {review_status}\nCompatibility: {compatibility}\n"
                    f"Label: {candidate.get('label', '')}\nArtifact: {preview.relative_to(project_dir)}"
                ),
                "is_current": candidate.get("id") == active_id,
                "candidate_id": candidate_id,
                "review_status": review_status,
                "compatibility_status": compatibility,
            }
        )
    return references


def _parse_workers_value(workers_str: str) -> int | None:
    """Parse the workers field: -1 for "auto" or blank, None if not an integer."""
    workers_str = workers_str.strip()
    if workers_str.lower() in ("auto", ""):
        return -1
    try:
        return int(workers_str)
    except ValueError:
        return None


def _directory_size_bytes(path: Path) -> int:
    """Return the total file size under ``path``, skipping unreadable entries."""
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for filename in files:
                try:
                    total += (Path(root) / filename).stat().st_size
                except OSError:
                    continue
    except OSError:
        return total
    return total


def _format_file_size(size_bytes: int) -> str:
    value = float(max(0, size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.0f} {unit}" if unit in {"B", "KB"} else f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} TB"


class MainWindow(QMainWindow):
    """Main window holding the project tree, preview and scene views, and properties."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("OpenFCD")
        self.setWindowIcon(get_app_icon())
        tokens.set_dark_mode(tokens.is_dark)
        self._prefs = get_prefs()
        self._apply_initial_geometry()
        self._session = SessionController(self)
        self._run_ctrl = RunController(self)
        self._frame_runner = SingleFrameRunner(self)
        self._auto_mask_flow = AutoMaskWorkflowController(self)
        self._run_result_loader = RunResultLoader()
        self._scene_coord = SceneCoordinator(self)
        self._exporter = ExportController(self)
        self._image_scale = ImageScale(self)
        self._compute_queue: list[int] = []  # frame indices still to compute
        self._mask_redraw_in_progress = False
        self._auto_mask_manual_edit_pending = False
        # Results of the loaded run, used for the per-frame η preview.
        self._run_eta_frames = None  # np.ndarray (N,H,W) or None
        self._run_eta_mean = None  # np.ndarray (H,W) or None
        self._loaded_run_id: str | None = None
        # Per-frame η keyed by frame index, filled by single-frame compute and by
        # loaded runs; cleared when a project opens, a new run starts or the
        # loaded run is deleted.
        self._frame_eta_cache: dict[int, np.ndarray] = {}
        self._setup_ui()
        self._connect_signals()
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        central.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._title_bar = TitleBarWidget(self)
        root.addWidget(self._title_bar)

        self._toolbar = Toolbar(parent=self)
        self._toolbar.new_project_clicked.connect(self._on_new)
        self._toolbar.open_clicked.connect(self._on_open)
        self._toolbar.save_clicked.connect(self._on_save)
        self._toolbar.run_clicked.connect(self._on_run)
        self._toolbar.cancel_clicked.connect(self._on_cancel)
        root.addWidget(self._toolbar)

        self._main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._main_splitter.setChildrenCollapsible(False)

        # Left: project tree
        self._sim_tree = SimTree(self)
        self._sim_tree.populate()
        self._main_splitter.addWidget(self._sim_tree)

        # Center: stacked preview area
        center_col = QWidget()
        center_layout = QVBoxLayout(center_col)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(0)

        # Stack pages: welcome label, image preview, scene container.
        self._center_stack = QStackedWidget()
        self._view_router = ViewRouter(self._center_stack)

        from PyQt6.QtWidgets import QLabel

        self._welcome = QLabel("Open or create a project to get started.")
        self._welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._welcome.setStyleSheet(f"color: {tokens.TEXT_MUTED}; font-size: 14px; padding: 40px;")
        self._center_stack.addWidget(self._welcome)  # index 0

        self._preview = PreviewWidget(self)
        self._center_stack.addWidget(self._preview)  # index 1

        # The scene container routes each scene type to its own view.
        from openfcd.gui.scenes.scene_container import SceneContainer

        self._scene_container = SceneContainer(self, session_controller=self._session)
        self._center_stack.addWidget(self._scene_container)  # index 2

        center_layout.addWidget(self._center_stack, 1)
        self._main_splitter.addWidget(center_col)

        # Right: properties panel
        self._properties = PropertiesPanel(self)
        self._main_splitter.addWidget(self._properties)

        self._main_splitter.setSizes([280, 770, 350])
        ss = self._prefs.splitter_state
        if ss:
            from PyQt6.QtCore import QByteArray

            self._main_splitter.restoreState(QByteArray(ss))
        root.addWidget(self._main_splitter, 1)

        self._frames: list[Path] = []
        self._current_frame_idx: int = -1
        self._selected_reference_path: Path | None = None

        # Current scene selection and per-scene slider positions
        self._current_scene_id: str | None = None
        self._scene_slider_pos: dict[str, int] = {}  # scene_id → last slider index

        self._view_router.register(
            "image_frame", lambda s, c: self._scene_coord.handle_image_frame(s, c)
        )
        self._view_router.register(
            "reference_image", lambda s, c: self._scene_coord.handle_reference_image(s, c)
        )
        self._view_router.register("images", lambda s, c: self._scene_coord.handle_images(s, c))
        self._view_router.register("run_item", lambda s, c: self._scene_coord.handle_run_item(s, c))
        self._view_router.register(
            "scene_item", lambda s, c: self._scene_coord.handle_scene_item(s, c)
        )
        self._view_router.set_default(lambda s, c: None)

        self._status_bar = StatusBar(self)
        self._status_bar.set_items(["Ready"])
        root.addWidget(self._status_bar)

    def _connect_signals(self) -> None:
        self._sim_tree.node_selected.connect(self._scene_coord.on_node_selected)
        self._sim_tree.set_reference_requested.connect(self._on_set_reference)
        self._sim_tree.set_reference_path_requested.connect(self._on_set_reference_path)
        self._sim_tree.approve_reference_candidate_requested.connect(
            self._on_approve_reference_candidate
        )
        self._sim_tree.build_full_sequence_reference_requested.connect(
            self._on_build_full_sequence_reference
        )
        self._sim_tree.import_single_reference_requested.connect(self._on_import_single_reference)
        self._sim_tree.assess_active_reference_requested.connect(self._on_assess_active_reference)
        self._sim_tree.compute_frame_requested.connect(self._on_compute_frame)
        self._sim_tree.new_scene_requested.connect(self._scene_coord.on_new_scene_requested)
        self._sim_tree.delete_scene_requested.connect(self._scene_coord.on_delete_scene_requested)
        self._sim_tree.duplicate_scene_requested.connect(
            self._scene_coord.on_duplicate_scene_requested
        )
        self._sim_tree.export_scene_requested.connect(self._exporter.on_export_scene_png)
        self._sim_tree.reveal_scene_requested.connect(self._scene_coord.on_reveal_scene)
        self._scene_container.scene_changed.connect(self._scene_coord.on_scene_changed)
        self._sim_tree.frame_disabled_requested.connect(self._on_disable_frame)
        self._sim_tree.frame_enabled_requested.connect(self._on_enable_frame)
        self._sim_tree.frames_disabled_requested.connect(self._on_disable_frames)
        self._sim_tree.frames_enabled_requested.connect(self._on_enable_frames)
        self._sim_tree.frames_compute_requested.connect(self._on_compute_frames)
        self._sim_tree.runs_delete_requested.connect(self._on_delete_runs)
        self._properties.run_summary_panel.qc_summary_clicked.connect(
            self._scene_coord.on_qc_summary_requested
        )
        self._properties.run_summary_panel.view_eta_clicked.connect(
            self._scene_coord.on_view_run_eta_requested
        )
        self._properties.run_summary_panel.view_eta_samples_clicked.connect(
            self._scene_coord.on_view_run_eta_samples_requested
        )
        self._properties.run_summary_panel.view_rms_clicked.connect(
            self._scene_coord.on_view_run_rms_requested
        )
        self._title_bar.menu_requested.connect(self._on_menu_requested)
        self._session.session_opened.connect(self._on_session_opened)
        self._session.session_modified.connect(self._on_session_dirty)
        self._session.session_saved.connect(self._on_session_saved)
        self._run_ctrl.stage_event.connect(self._on_stage_event)
        self._run_ctrl.run_finished.connect(self._on_run_finished)
        self._run_ctrl.run_failed.connect(self._on_run_failed)
        self._frame_runner.frame_done.connect(self._on_single_frame_done)
        self._frame_runner.frame_failed.connect(self._on_single_frame_failed)
        self._frame_runner.frame_progress.connect(self._on_single_frame_progress)
        self._frame_runner.reference_resolved.connect(self._session.cache_reference)
        self._frame_runner.worker_finished.connect(self._drain_compute_queue)
        self._image_scale.measured.connect(self._on_image_scale_measured)
        self._toolbar.preview_changed.connect(self._on_preview_changed)
        self._toolbar.overlap_changed.connect(self._on_overlap_changed)
        self._toolbar.colorbar_changed.connect(self._on_colorbar_changed)
        # PNG export from the preview context menu
        self._preview.export_png_requested.connect(self._exporter.export_current_view_png)
        self._preview.pixel_hovered.connect(self._on_pixel_hover)
        self._preview.image_displayed.connect(self._scene_coord.on_preview_image_displayed)
        self._preview.frame_changed.connect(self._on_slider_frame_changed)
        self._properties.set_ref_clicked.connect(self._on_set_reference_selected)
        self._properties.compute_frame_clicked.connect(
            lambda: self._on_compute_frame(self._current_frame_idx)
        )
        self._properties.run_all_clicked.connect(self._on_run)
        viz = self._properties.viz_settings_panel
        viz.apply_clicked.connect(self._scene_coord.on_viz_apply)
        viz.reset_clicked.connect(self._scene_coord.on_viz_reset)
        viz.export_png_clicked.connect(lambda: self._exporter.export_current_scene_rendered("png"))
        viz.export_pdf_clicked.connect(lambda: self._exporter.export_current_scene_rendered("pdf"))
        self._properties.draw_roi_clicked.connect(self._on_start_roi)
        self._properties.draw_mask_clicked.connect(self._on_start_mask)
        self._properties.trace_body_edge_clicked.connect(self._on_start_edge)
        self._properties.cancel_drawing_clicked.connect(self._on_cancel_drawing)
        self._properties.auto_mask_clicked.connect(self._on_auto_mask_start_or_continue)
        self._properties.mask_mode_changed.connect(self._on_mask_mode_changed)
        self._properties.auto_mask_next_clicked.connect(self._on_auto_mask_next)
        self._properties.auto_mask_mark_present_clicked.connect(self._on_auto_mask_confirm)
        self._properties.auto_mask_mark_partial_clicked.connect(
            lambda: self._on_auto_mask_mark("partial")
        )
        self._properties.auto_mask_mark_absent_clicked.connect(
            lambda: self._on_auto_mask_mark("absent")
        )
        self._properties.auto_mask_mark_skipped_clicked.connect(
            lambda: self._on_auto_mask_mark("skipped")
        )
        self._properties.auto_mask_redraw_clicked.connect(self._on_redraw_current_mask)
        self._properties.auto_mask_infer_clicked.connect(self._on_auto_mask_infer)
        self._properties.auto_mask_accept_clicked.connect(self._on_auto_mask_accept)
        self._properties.auto_mask_cancel_clicked.connect(self._auto_mask_flow.cancel)
        self._properties.clear_annotation_clicked.connect(self._on_clear_annotation)
        self._auto_mask_flow.workflow_changed.connect(
            self._properties.image_properties_panel.set_auto_mask_workflow
        )
        self._auto_mask_flow.frame_states_changed.connect(self._sim_tree.set_frame_mask_states)
        self._auto_mask_flow.navigate_to_frame.connect(self._navigate_to_frame_name)
        self._auto_mask_flow.status_changed.connect(
            lambda message: self._status_bar.set_items([message])
        )
        self._auto_mask_flow.progress_changed.connect(self._on_auto_mask_progress)
        self._auto_mask_flow.busy_changed.connect(self._on_auto_mask_busy_changed)
        self._auto_mask_flow.candidate_completed.connect(self._on_auto_mask_candidate_completed)
        self._auto_mask_flow.candidate_accepted.connect(self._on_auto_mask_candidate_accepted)
        self._auto_mask_flow.project_mask_mode_requested.connect(self._set_project_mask_mode)
        self._auto_mask_flow.failed.connect(self._on_auto_mask_failed)
        self._preview.roi_completed.connect(self._on_roi_completed)
        self._preview.mask_completed.connect(self._on_mask_completed)
        self._preview.edge_completed.connect(self._on_edge_completed)
        self._preview.annotation_cancelled.connect(self._on_annotation_cancelled)
        self._preview.point_placed.connect(self._on_point_placed)
        self._properties.dilate_changed.connect(self._on_dilate_changed)
        self._properties.highpass_sigma_changed.connect(self._on_highpass_sigma_changed)
        self._properties.taper_alpha_changed.connect(self._on_taper_alpha_changed)
        self._properties.edge_nan_changed.connect(self._on_edge_nan_changed)
        self._properties.small_hole_fill_changed.connect(self._on_small_hole_fill_changed)

        from PyQt6.QtGui import QKeySequence, QShortcut

        self._shortcut_new_eta = QShortcut(QKeySequence("Ctrl+N"), self)
        self._shortcut_new_eta.activated.connect(self._on_shortcut_new_eta)
        self._shortcut_save = QShortcut(QKeySequence(QKeySequence.StandardKey.Save), self)
        self._shortcut_save.activated.connect(self._on_save)

    def _on_shortcut_new_eta(self) -> None:
        """Create an η map if a scene node is selected, otherwise a new project (Ctrl/⌘+N)."""
        item = self._sim_tree.currentItem()
        if item is None:
            self._on_new()  # no selection → fall back to New Project
            return
        node_type = item.data(0, ROLE_NODE_TYPE)
        if node_type in (NodeType.SCENE_ITEM, NodeType.SCENES):
            self._scene_coord.on_new_scene_requested("eta_map")
        else:
            self._on_new()

    # Scene and frame signal handlers
    def _on_preview_changed(self, on: bool) -> None:
        """Re-apply the η overlay after the toolbar Preview toggle changes."""
        self._reapply_run_eta()
        self._status_bar.set_items(["Ready", "Preview: ON" if on else "Preview: OFF"])

    def _on_overlap_changed(self, on: bool) -> None:
        """Re-apply the η overlay after the Overlap checkbox changes."""
        self._reapply_run_eta()

    def _on_colorbar_changed(self, on: bool) -> None:
        """Re-apply the η overlay after the Colorbar checkbox changes."""
        self._reapply_run_eta()

    def _on_pixel_hover(self, row: int, col: int, value: int) -> None:
        if self._run_ctrl.is_running or self._frame_runner.is_running:
            return  # keep the progress message
        base = ["Ready"]
        if self._frames:
            base.append(f"{len(self._frames)} frames")
        base.append(f"({row}, {col})  val={value}")
        self._status_bar.set_items(base)

    def _on_slider_frame_changed(self, index: int) -> None:
        """Show the source image of a frame and its η overlay, if available."""
        if 0 <= index < len(self._frames):
            self._current_frame_idx = index
            # Tests may call this on a MainWindow created without __init__.
            # getattr on such a QObject raises inside Qt before the default
            # applies; reading __dict__ is safe.
            flow = self.__dict__.get("_auto_mask_flow")
            if flow is not None:
                flow.set_current_frame(self._frames[index].name)
            self._selected_reference_path = None
            loaded_now = self._preview.set_image_async(self._frames[index])
            self._prefetch_neighbor_frames(index)
            if loaded_now:
                self._refresh_current_annotation_overlay()
                # A cache hit displays immediately, so re-apply η now.
                self._reapply_run_eta()

    def _prefetch_neighbor_frames(self, index: int) -> None:
        """Warm the preview cache for likely next/previous frame navigation."""
        paths = [self._frames[i] for i in (index - 1, index + 1) if 0 <= i < len(self._frames)]
        if paths and hasattr(self._preview, "prefetch_images"):
            self._preview.prefetch_images(paths)

    def _on_disable_frame(self, idx: int) -> None:
        self._on_disable_frames([idx])

    def _on_enable_frame(self, idx: int) -> None:
        self._on_enable_frames([idx])

    def _on_disable_frames(self, idxs: list[int]) -> None:
        if not idxs:
            return
        for i in idxs:
            self._sim_tree.set_frame_disabled(i, True)
        if self._session.has_project and self._session.project:
            proj = self._session.project
            current = set(proj.data.disabled_frame_indices)
            current.update(int(i) for i in idxs)
            proj.data.disabled_frame_indices = sorted(current)
            self._session.mark_dirty()
            self._session.save()
            self._auto_mask_flow.set_disabled_indices(proj.data.disabled_frame_indices)
            self._status_bar.set_items(
                [
                    "Frames disabled",
                    f"{len(set(int(i) for i in idxs))} selected; "
                    f"{len(proj.data.disabled_frame_indices)} excluded from FCD",
                ]
            )

    def _on_enable_frames(self, idxs: list[int]) -> None:
        if not idxs:
            return
        for i in idxs:
            self._sim_tree.set_frame_disabled(i, False)
        if self._session.has_project and self._session.project:
            proj = self._session.project
            drop = {int(i) for i in idxs}
            proj.data.disabled_frame_indices = [
                i for i in proj.data.disabled_frame_indices if i not in drop
            ]
            self._session.mark_dirty()
            self._session.save()
            self._auto_mask_flow.set_disabled_indices(proj.data.disabled_frame_indices)
            self._status_bar.set_items(
                [
                    "Frames enabled",
                    f"{len(drop)} selected; "
                    f"{len(proj.data.disabled_frame_indices)} remain excluded",
                ]
            )

    def _on_set_reference(self, idx: int) -> None:
        """Set a frame as the reference and exclude it from computation.

        The reference frame has zero deformation by construction.
        """
        if not self._session.has_project or idx < 0:
            return
        proj = self._session.project
        if proj and 0 <= idx < len(self._frames):
            self._set_reference_source("use_existing", self._frames[idx].name)
            self._sim_tree.update_ref_mark(idx)
            if idx not in proj.data.disabled_frame_indices:
                self._on_disable_frames([idx])

    def _set_reference_source(self, mode: str, source: str) -> None:
        """Use the image ``source`` as the reference in place of any active candidate."""
        reference = self._session.project.reference
        reference.mode = mode
        reference.source = source
        reference.active_id = ""
        for candidate in reference.candidates:
            if candidate.get("status") == "active":
                candidate["status"] = "reviewed"
        self._session.invalidate_reference_cache()
        self._session.mark_dirty()

    def _on_set_reference_path(self, path: str) -> None:
        """Use an image in the project folder as the reference without adding a frame.

        A reference candidate must have been approved first.
        """
        if not self._session.has_project or not self._session.project_path:
            return
        candidate = Path(path)
        try:
            candidate.relative_to(self._session.project_path)
        except ValueError:
            return
        if not candidate.is_file():
            return
        proj = self._session.project
        if proj is None:
            return
        candidate_id = ""
        for item in list(getattr(proj.reference, "candidates", []) or []):
            artifacts = item.get("artifacts", {})
            for rel in (artifacts.get("preview"), artifacts.get("array")):
                if rel and (self._session.project_path / str(rel)).resolve() == candidate.resolve():
                    candidate_id = str(item.get("id", ""))
                    break
            if candidate_id:
                break
        if candidate_id:
            from openfcd.core.reference_candidates import activate_candidate

            try:
                activate_candidate(proj, candidate_id)
            except ValueError as err:
                QMessageBox.warning(self, "Reference Candidate Not Approved", str(err))
                return
            self._session.invalidate_reference_cache()
            self._session.mark_dirty()
        else:
            self._set_reference_source("use_existing", candidate.name)
        self._sim_tree.update_reference_path_mark(str(candidate))

    def _on_approve_reference_candidate(self, candidate_id: str) -> None:
        """Ask for approval of a reference candidate, then record it and save the project."""
        if (
            not self._session.has_project
            or not self._session.project_path
            or not self._session.project
        ):
            return
        candidate = next(
            (
                item
                for item in self._session.project.reference.candidates
                if item.get("id") == candidate_id
            ),
            None,
        )
        if candidate is None:
            QMessageBox.warning(self, "Reference Candidate", f"Unknown candidate: {candidate_id}")
            return
        compatibility = str(candidate.get("compatibility", {}).get("status") or "not assessed")
        answer = QMessageBox.question(
            self,
            "Approve Reference Candidate",
            (
                f"Allow '{candidate_id}' to be used as the reference?\n\n"
                f"Compatibility: {compatibility}\n"
                "The approval is saved in the project. Compatibility warnings remain visible."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        from openfcd.core.reference_candidates import approve_candidate

        approve_candidate(candidate)
        self._session.mark_dirty()
        self._session.save()
        self._show_project()
        self._status_bar.set_items(["Ready", f"Reference candidate approved: {candidate_id}"])

    def _on_set_reference_selected(self) -> None:
        if self._selected_reference_path is not None:
            self._on_set_reference_path(str(self._selected_reference_path))
        else:
            self._on_set_reference(self._current_frame_idx)

    def _on_compute_frames(self, idxs: list[int]) -> None:
        """Compute the given frames one after another, skipping disabled ones."""
        if not idxs or not self._can_compute():
            return
        proj = self._session.project
        disabled = set(proj.data.disabled_frame_indices)
        self._compute_queue = [int(i) for i in idxs if int(i) not in disabled]
        skipped = len(idxs) - len(self._compute_queue)
        if skipped:
            self._status_bar.set_items([f"Skipped {skipped} disabled frame(s)"])
        self._drain_compute_queue()

    def _drain_compute_queue(self) -> None:
        if self._compute_queue and not self._frame_runner.is_running:
            self._on_compute_frame(self._compute_queue.pop(0))

    def _can_compute(self) -> bool:
        """Return whether a computation can start now; tell the user if it cannot."""
        if not self._session.has_project:
            QMessageBox.information(self, "No Project", "Create or open a project first.")
            return False
        if self._auto_mask_flow.is_running:
            QMessageBox.information(
                self, "Auto Mask Running", "Finish or cancel Auto Mask before you compute."
            )
            return False
        if self._run_ctrl.is_running:
            QMessageBox.information(
                self, "Run in Progress", "Wait for the run to finish or cancel it first."
            )
            return False
        if not self._session.project.reference.source:
            QMessageBox.warning(
                self,
                "Reference Required",
                "Right-click an image in the project tree and choose Set as Reference.",
            )
            return False
        return True

    def _on_compute_frame(self, idx: int) -> None:
        """Compute a single frame in a background thread and show the result."""
        if self._frame_runner.is_running:
            self._status_bar.set_items(["Running", "Another frame is still being computed"])
            return
        if not 0 <= idx < len(self._frames) or not self._can_compute():
            self._compute_queue.clear()
            return
        proj = self._session.project
        if idx in proj.data.disabled_frame_indices:
            self._status_bar.set_items([f"Frame {idx + 1} is disabled and was skipped"])
            self._drain_compute_queue()
            return

        self._sync_compute_panel_to_project()
        if not self._ensure_optical_config_ready(interactive=True):
            self._compute_queue.clear()
            return

        self._toolbar.set_running(True)
        self._status_bar.set_items(["Running", f"Computing frame {idx + 1}…"])
        self._status_bar.show_progress(0, 100)
        self._frame_runner.start_compute(
            frame_index=idx,
            project=proj.model_copy(deep=True),  # the worker may modify it
            project_dir=self._session.project_path,
            frame_path=self._frames[idx],
            annotation=self._session.annotation,
            cached_reference=self._session.get_cached_reference(),
            reference_key=self._session.reference_key(),
        )

    def _on_single_frame_done(self, idx: int, eta_mm) -> None:
        """Cache the η (mm) of frame ``idx`` and show it if that frame is selected."""
        self._toolbar.set_running(False)
        self._status_bar.hide_progress()
        self._frame_eta_cache[idx] = eta_mm
        label = f"Frame {idx + 1}"
        if np.isnan(eta_mm).all():
            self._status_bar.set_items(["Done", label, "No valid η values"])
        else:
            low, high = np.nanpercentile(eta_mm, [2, 98])
            self._status_bar.set_items(["Done", label, f"η ∈ [{low:.3f}, {high:.3f}] mm"])

        self._toolbar.set_preview_available(True)
        if not self._toolbar.preview_on():
            self._toolbar.set_preview_on(True)
        if idx == self._current_frame_idx:
            self._center_stack.setCurrentWidget(self._preview)
            self._reapply_run_eta()

    def _on_single_frame_failed(self, error: str) -> None:
        self._toolbar.set_running(False)
        self._status_bar.hide_progress()
        if "cancel" in error.lower():
            self._status_bar.set_items(["Cancelled", "Frame computation"])
            return
        # The dialog runs an event loop, in which the next frame would start.
        self._compute_queue.clear()
        self._status_bar.set_items(["Failed", error[:80]])
        QMessageBox.warning(self, "Compute Failed", f"The frame could not be computed.\n\n{error}")

    def _on_single_frame_progress(self, pct: int, label: str) -> None:
        self._status_bar.set_progress(pct)
        self._status_bar.set_items(["Running", label, f"{pct}%"])

    def _sync_compute_panel_to_project(self) -> None:
        """Copy the Compute panel values into the project before computing."""
        if not self._session.has_project:
            return
        panel = self._properties.compute_panel
        proj = self._session.project

        # Checker cell side length, stored under the key pattern_period_mm.
        try:
            val = float(panel._period_mm.text())
            if val > 0:
                proj.geometry.pattern_period_mm = val
        except ValueError:
            pass

        try:
            proj.process.flatfield_sigma = float(panel._flatfield.text())
        except ValueError:
            pass

        try:
            proj.process.taper.alpha = float(panel._taper_alpha.text())
        except ValueError:
            pass

        try:
            proj.process.edge_nan_mm = float(panel._edge_nan.text())
        except ValueError:
            pass

        detrend = panel._detrend.currentText()
        VALID_DETRENDS = {"plane", "none"}
        if detrend in VALID_DETRENDS:
            proj.process.detrend = detrend

        preset = panel._preset.currentText()
        glass_thickness_mm = None
        fluid_depth_mm = None
        try:
            parsed = float(panel._glass_mm.text())
            if parsed >= 0:
                glass_thickness_mm = parsed
        except ValueError:
            pass
        try:
            parsed = float(panel._fluid_mm.text())
            if parsed > 0:
                fluid_depth_mm = parsed
        except ValueError:
            pass
        _apply_optical_preset_with_dimensions(
            proj,
            preset,
            glass_thickness_mm=glass_thickness_mm,
            fluid_depth_mm=fluid_depth_mm,
        )

        # The image panel edits the same two values.
        img_panel = self._properties.image_properties_panel
        img_panel.set_taper_alpha(proj.process.taper.alpha)
        img_panel.set_edge_nan_mm(proj.process.edge_nan_mm)

        self._session.mark_dirty()

    def _populate_compute_panel_from_project(self) -> None:
        """Refresh the Compute panel and the image tuning fields from the project."""
        if not self._session.has_project:
            return

        proj = self._session.project
        panel = self._properties.compute_panel
        stack = proj.geometry.optical_stack
        layers = stack.layers

        panel._period_mm.setText(f"{proj.geometry.pattern_period_mm:g}")
        glass_mm = 0.0
        fluid_mm = 0.0
        if stack.preset == "pattern_below_window" and len(layers) >= 2:
            glass_mm = layers[0].thickness_mm
            fluid_mm = layers[-1].thickness_mm
        elif stack.preset == "immersed_pattern" and layers:
            fluid_mm = layers[-1].thickness_mm
        elif stack.preset == "custom":
            glass_mm = next(
                (layer.thickness_mm for layer in layers if layer.medium == "glass"), 0.0
            )
            fluid_mm = layers[-1].thickness_mm if layers else 0.0
        panel._glass_mm.setText(f"{glass_mm:g}")
        panel._fluid_mm.setText(f"{fluid_mm:g}")
        panel._flatfield.setText(f"{proj.process.flatfield_sigma:g}")
        panel._taper_alpha.setText(f"{proj.process.taper.alpha:g}")
        panel._edge_nan.setText(f"{proj.process.edge_nan_mm:g}")
        panel._workers.setText("auto" if proj.run.workers is None else str(proj.run.workers))

        preset_idx = panel._preset.findText(proj.geometry.optical_stack.preset)
        if preset_idx >= 0:
            panel._preset.setCurrentIndex(preset_idx)

        detrend_idx = panel._detrend.findText(proj.process.detrend)
        if detrend_idx >= 0:
            panel._detrend.setCurrentIndex(detrend_idx)

        img_panel = self._properties.image_properties_panel
        img_panel.set_highpass_sigma(float(getattr(proj.process, "highpass_sigma_px", 0.0)))
        img_panel.set_taper_alpha(float(proj.process.taper.alpha))
        img_panel.set_edge_nan_mm(float(proj.process.edge_nan_mm))
        img_panel.set_small_hole_fill_radius(
            float(getattr(proj.process, "small_hole_fill_radius_mm", 1.0))
        )

    def _ensure_optical_config_ready(self, *, interactive: bool) -> bool:
        """Repair empty preset-backed stacks and reject empty custom stacks."""
        if not self._session.has_project:
            return False

        proj = self._session.project
        repaired = _repair_optical_config(proj, self._session)
        if repaired:
            self._populate_compute_panel_from_project()

        stack = proj.geometry.optical_stack
        if stack.preset == "custom" and not stack.layers:
            self._status_bar.set_items(["Error", "Custom optical stack has no layers"])
            if interactive:
                QMessageBox.warning(
                    self,
                    "Optical Stack Incomplete",
                    "The custom optical stack has no layers. "
                    "Configure at least one layer before you compute.",
                )
            return False
        return True

    # Theme
    def _apply_theme(self) -> None:
        t = tokens
        t.apply_qt_palette()
        self.setStyleSheet(f"""
            QMainWindow, QWidget {{
                background: {t.BG_PRIMARY};
                color: {t.TEXT_PRIMARY};
                font-family: {t.FONT_UI};
                font-size: 13px;
            }}
            QLabel {{
                background: transparent;
            }}
            QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox,
            QComboBox, QListView, QTreeView, QTableView {{
                background: {t.BG_TERTIARY};
                color: {t.TEXT_PRIMARY};
                border: 1px solid {t.BORDER_SUBTLE};
                selection-background-color: {t.SELECTION_BG};
                selection-color: {t.TEXT_PRIMARY};
            }}
            QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled,
            QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
                color: {t.TEXT_MUTED};
                background: {t.BG_SECONDARY};
            }}
            QComboBox QAbstractItemView {{
                background: {t.BG_TERTIARY};
                color: {t.TEXT_PRIMARY};
                selection-background-color: {t.SELECTION_BG};
                selection-color: {t.TEXT_PRIMARY};
            }}
            QMenu {{
                background-color: {t.BG_TERTIARY};
                color: {t.TEXT_PRIMARY};
                border: 1px solid {t.BORDER_SUBTLE};
                padding: 4px;
            }}
            QMenu::item {{
                background: transparent;
                color: {t.TEXT_PRIMARY};
                padding: 5px 22px;
            }}
            QMenu::item:selected {{
                background-color: {t.SELECTION_BG};
                color: {t.TEXT_PRIMARY};
            }}
            QSlider {{
                background: transparent;
            }}
            QSlider::groove:horizontal {{
                background: {t.BORDER_SUBTLE};
                height: 4px;
                border-radius: 2px;
            }}
            QSlider::sub-page:horizontal {{
                background: {t.ACCENT_CLAY};
                border-radius: 2px;
            }}
            QSlider::handle:horizontal {{
                background: {t.ACCENT_CLAY};
                width: 12px;
                height: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }}
            QSplitter::handle {{
                background: {t.BORDER_SUBTLE};
                width: 1px;
            }}
        """)
        if hasattr(self, "_welcome"):
            self._welcome.setStyleSheet(f"color: {t.TEXT_MUTED}; font-size: 14px; padding: 40px;")

    # Window geometry
    def _apply_initial_geometry(self) -> None:
        """Restore the saved geometry, or center the window at up to 90 % of the screen."""
        from PyQt6.QtCore import QByteArray
        from PyQt6.QtGui import QGuiApplication

        geo = self._prefs.window_geometry
        if geo:
            ok = self.restoreGeometry(QByteArray(geo))
            if ok:
                self._clamp_to_available_screen()
                ws = self._prefs.window_state
                if ws:
                    self.restoreState(QByteArray(ws))
                return
        # First launch or unreadable state: fit to the screen and center.
        screen = self.screen() or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        target_w = min(1400, int(avail.width() * 0.9))
        target_h = min(900, int(avail.height() * 0.9))
        self.resize(target_w, target_h)
        self.move(
            avail.x() + (avail.width() - target_w) // 2,
            avail.y() + (avail.height() - target_h) // 2,
        )

    def _clamp_to_available_screen(self) -> None:
        """Ensure the window frame is fully within the current screen's available area."""
        from PyQt6.QtGui import QGuiApplication

        screen = self.screen() or QGuiApplication.primaryScreen()
        avail = screen.availableGeometry()
        g = self.frameGeometry()
        if avail.contains(g):
            return
        new_w = min(g.width(), avail.width())
        new_h = min(g.height(), avail.height())
        self.resize(new_w, new_h)
        nx = max(avail.x(), min(g.x(), avail.right() - new_w))
        ny = max(avail.y(), min(g.y(), avail.bottom() - new_h))
        self.move(nx, ny)

    def _save_window_state(self) -> None:
        """Persist geometry, window state, and splitter state to prefs."""
        try:
            self._prefs.window_geometry = bytes(self.saveGeometry())
            self._prefs.window_state = bytes(self.saveState())
            if hasattr(self, "_main_splitter"):
                self._prefs.splitter_state = bytes(self._main_splitter.saveState())
        except Exception:
            pass  # never block app close on a settings-write failure

    # Application events
    def closeEvent(self, event) -> None:
        if not self._confirm_unsaved_changes():
            event.ignore()
            return
        discard_changes = self._session.is_dirty
        # A QThread must not be destroyed while it runs.
        self._compute_queue.clear()
        self._frame_runner.discard()
        self._auto_mask_flow.stop(wait_msec=3000)
        self._frame_runner.cancel(wait_msec=3000)
        self._scene_coord.stop_qc_summary(wait_msec=10000)
        self._exporter.wait_for_exports(wait_msec=30000)
        if self._run_ctrl.is_running:
            self._run_ctrl.cancel(wait_msec=10000)
            # The worker saved the annotation as it was when the run started.
            if not discard_changes:
                self._session.save()
        self._save_window_state()
        self._session.close()
        event.accept()

    def _confirm_unsaved_changes(self) -> bool:
        """Offer to save unsaved changes; return False if the project must stay open."""
        if not self._session.is_dirty:
            return True
        reply = QMessageBox.question(
            self,
            "Unsaved Changes",
            "The project has unsaved changes. Save them before closing it?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if reply == QMessageBox.StandardButton.Save:
            return self._on_save()
        return reply != QMessageBox.StandardButton.Cancel

    def _on_save(self) -> bool:
        """Save the project; tell the user and return False if that fails."""
        try:
            self._session.save()
        except OSError as err:
            QMessageBox.warning(self, "Save Failed", f"The project could not be saved.\n\n{err}")
            return False
        return True

    def _can_leave_project(self) -> bool:
        """Return whether another project may replace the current one."""
        if self._run_ctrl.is_running:
            QMessageBox.warning(
                self, "Run in Progress", "Wait for the run to finish or cancel it first."
            )
            return False
        return self._confirm_unsaved_changes()

    def _on_menu_requested(self, menu_name: str) -> None:
        from PyQt6.QtGui import QCursor
        from PyQt6.QtWidgets import QMenu

        menu = QMenu(self)

        builders = {
            "File": self._build_file_menu,
            "Edit": self._build_edit_menu,
            "Run": self._build_run_menu,
            "Scenes": self._build_scenes_menu,
            "Tools": self._build_tools_menu,
            "View": self._build_view_menu,
            "Help": self._build_help_menu,
        }
        builder = builders.get(menu_name)
        if builder is None:
            act = menu.addAction(f"Unknown menu: {menu_name}")
            act.setEnabled(False)
        else:
            builder(menu)

        menu.exec(QCursor.pos())

    # Menu builders
    def _build_file_menu(self, menu) -> None:
        menu.addAction("New Project...", self._on_new)
        menu.addAction("Open Project...", self._on_open)
        recent_menu = menu.addMenu("Recent Projects")
        self._populate_recent_projects_menu(recent_menu)
        menu.addSeparator()
        save_act = menu.addAction("Save", self._on_save)
        save_act.setEnabled(self._session.has_project)
        reimport_act = menu.addAction("Re-import Frames...", self._on_reimport_frames)
        reimport_act.setEnabled(self._session.has_project)
        ref_menu = menu.addMenu("References")
        import_ref = ref_menu.addAction("Import Single Image…", self._on_import_single_reference)
        import_ref.setEnabled(self._session.has_project)
        build_ref = ref_menu.addAction(
            "Build Full-sequence Candidate", self._on_build_full_sequence_reference
        )
        build_ref.setEnabled(self._session.has_project)
        assess_ref = ref_menu.addAction("Assess Active Reference", self._on_assess_active_reference)
        assess_ref.setEnabled(self._session.has_project)
        export_act = menu.addAction(
            "Export Current View as PNG…", self._exporter.export_current_view_png
        )
        export_act.setEnabled(self._center_stack.currentIndex() > 0)
        menu.addSeparator()
        menu.addAction("Exit", self.close)

    def _on_reimport_frames(self) -> None:
        """Scan the frame folder again and offer the frame selection."""
        if self._run_ctrl.is_running or self._frame_runner.is_running:
            QMessageBox.warning(
                self,
                "Computation in Progress",
                "Wait for the computation to finish or cancel it before you re-import frames.",
            )
            return
        if self._session.has_project:
            self._show_project(select_frames=True)

    def _on_import_single_reference(self) -> None:
        if (
            not self._session.has_project
            or not self._session.project_path
            or not self._session.project
        ):
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "Import Reference Image", "", "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not filename:
            return
        from openfcd.core.reference_candidates import register_candidate, write_candidate
        from openfcd.pipeline.compute import load_gray

        candidate_id, ok = QInputDialog.getText(
            self,
            "Reference Candidate",
            "Candidate ID:",
            text=f"import-{datetime.now(UTC):%Y%m%d-%H%M%S}",
        )
        if not ok or not candidate_id.strip():
            return
        path = Path(filename)
        try:
            candidate = write_candidate(
                self._session.project_path,
                candidate_id=candidate_id.strip(),
                label=path.name,
                kind="single",
                array=load_gray(path),
                mask=None,
                graph={"nodes": [{"kind": "single_import", "source": str(path)}]},
            )
            register_candidate(self._session.project, candidate)
            self._session.save()
            self._show_project()
        except Exception as err:
            QMessageBox.critical(self, "Import Reference", str(err))

    def _on_build_full_sequence_reference(self) -> None:
        if (
            not self._session.has_project
            or not self._session.project_path
            or not self._session.project
        ):
            return
        from openfcd.core.reference_candidates import (
            build_masked_mean,
            frames_missing_body_masks,
            register_candidate,
            write_candidate,
        )

        project = self._session.project
        candidate_id = f"{project.name}-full-sequence-{datetime.now(UTC):%Y%m%d-%H%M%S}"
        disabled = set(project.data.disabled_frame_indices)
        frames = [path for i, path in enumerate(self._frames) if i not in disabled]
        if not frames:
            QMessageBox.warning(self, "Build Reference", "The project has no enabled frames.")
            return
        missing_masks = frames_missing_body_masks(frames, self._session.annotation)
        if missing_masks:
            preview = ", ".join(path.name for path in missing_masks[:3])
            QMessageBox.warning(
                self,
                "Body Masks Required",
                (
                    f"Only {len(frames) - len(missing_masks)} of {len(frames)} enabled frames "
                    "have a saved body mask.\n\n"
                    "Run Auto Mask and accept the result, then build the candidate.\n"
                    f"Frames without a mask: {preview}"
                ),
            )
            return
        progress = QProgressDialog(
            f"Building full-sequence reference candidate: 0 / {len(frames)} frames",
            None,
            0,
            len(frames),
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()
        QApplication.processEvents()

        def report_progress(done: int, total: int) -> None:
            progress.setMaximum(total)
            progress.setValue(done)
            progress.setLabelText(
                f"Building full-sequence reference candidate: {done} / {total} frames"
            )
            QApplication.processEvents()

        try:
            scale = project_scale(project, self._session.project_path)
            pad = body_padding_px(self._session.annotation, scale)
            array, coverage, build = build_masked_mean(
                frames,
                self._session.annotation,
                pad_px=pad,
                progress=report_progress,
            )
            graph = {
                "nodes": [
                    {"kind": "sources", "selection": "all", "count": len(frames)},
                    {"kind": "per_frame_masks", "pad_px": pad},
                    {"kind": "masked_stream_mean", **build},
                    {
                        "kind": "edge_residual_occluders",
                        "frames": build.get("edge_occluder_frames", 0),
                        "fraction": build.get("edge_occluder_fraction", 0.0),
                    },
                    {
                        "kind": "carrier_envelope_reconstruction",
                        "coverage_fraction": build["coverage_fraction"],
                    },
                ]
            }
            candidate = write_candidate(
                self._session.project_path,
                candidate_id=candidate_id,
                label=f"full sequence masked mean ({len(frames)} frames)",
                kind="masked_mean_reconstructed",
                array=array,
                mask=coverage,
                graph=graph,
            )
            register_candidate(self._session.project, candidate)
            self._session.save()
            self._show_project()
        except Exception as err:
            QMessageBox.critical(self, "Build Reference", str(err))
        finally:
            progress.close()

    def _on_assess_active_reference(self) -> None:
        if (
            not self._session.has_project
            or not self._session.project_path
            or not self._session.project
        ):
            return
        from openfcd.core.reference_candidates import assess_candidate

        active_id = str(self._session.project.reference.active_id or "")
        candidate = next(
            (
                item
                for item in self._session.project.reference.candidates
                if item.get("id") == active_id
            ),
            None,
        )
        if candidate is None:
            QMessageBox.information(
                self,
                "Assess Reference",
                "The active reference is not a candidate. Import or build a candidate first.",
            )
            return
        try:
            report = assess_candidate(self._session.project_path, candidate, [])
            self._session.save()
            QMessageBox.information(self, "Reference Compatibility", json.dumps(report, indent=2))
        except Exception as err:
            QMessageBox.critical(self, "Assess Reference", str(err))

    def _populate_recent_projects_menu(self, recent_menu) -> None:
        recents = self._prefs.recent_projects
        if not recents:
            none_act = recent_menu.addAction("(none)")
            none_act.setEnabled(False)
        else:
            for path in recents:
                exists = Path(path).exists()
                label = path if exists else f"{path}  (missing)"
                act = recent_menu.addAction(label)
                act.triggered.connect(lambda _checked=False, p=path: self._open_project_path(p))
        recent_menu.addSeparator()
        clear_act = recent_menu.addAction("Clear Recent")
        clear_act.setEnabled(bool(recents))
        clear_act.triggered.connect(self._on_clear_recent)

    def _on_clear_recent(self) -> None:
        self._prefs.clear_recent_projects()
        self._status_bar.set_items(["Ready", "Recent projects cleared"])

    def _build_edit_menu(self, menu) -> None:
        clear_act = menu.addAction("Clear Recent Projects", self._on_clear_recent)
        clear_act.setEnabled(bool(self._prefs.recent_projects))
        menu.addSeparator()
        menu.addAction("Reset UI Preferences", self._on_reset_prefs)

    def _on_reset_prefs(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset UI Preferences",
            "Reset all UI preferences (last directories, last parameters, recent list)?\n"
            "This does not modify any project files.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._prefs.reset()
            self._status_bar.set_items(["Ready", "UI preferences reset"])

    def _build_run_menu(self, menu) -> None:
        run_act = menu.addAction("Run All Frames", self._on_run)
        run_act.setEnabled(self._session.has_project)
        menu.addSeparator()
        menu.addAction("Cancel", self._on_cancel)

    def _build_scenes_menu(self, menu) -> None:
        menu.addAction("Show Start Page", self._scene_coord.show_start_page)
        menu.addAction(
            "Show Image Preview",
            lambda: self._center_stack.setCurrentWidget(self._preview),
        )

    def _build_tools_menu(self, menu) -> None:
        validate_act = menu.addAction(
            "Validate Optical Stack",
            self._on_validate_optical_stack,
        )
        validate_act.setEnabled(self._session.has_project)

        reset_act = menu.addAction(
            "Revert Compute Settings",
            self._populate_compute_panel_from_project,
        )
        reset_act.setEnabled(self._session.has_project)

    def _on_validate_optical_stack(self) -> None:
        if self._ensure_optical_config_ready(interactive=True):
            self._status_bar.set_items(["Ready", "Optical stack is complete"])

    def _build_view_menu(self, menu) -> None:
        menu.addAction("Toggle Dark Mode", lambda: tokens.set_dark_mode(not tokens.is_dark))

    def _build_help_menu(self, menu) -> None:
        menu.addAction("About OpenFCD", self._on_about)
        menu.addAction("Open Documentation", self._on_open_docs)

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            "About OpenFCD",
            f"<b>OpenFCD</b> v{__version__}<br>"
            "Free-surface height reconstruction from synthetic-Schlieren video.<br><br>"
            "Pipeline: Preprocess → Compute → Postprocess.",
        )

    def _on_open_docs(self) -> None:
        QDesktopServices.openUrl(QUrl("https://github.com/xunhe730/OpenFCD#readme"))

    # Session events
    def _on_session_opened(self, _path: str) -> None:
        self._compute_queue.clear()
        self._frame_runner.discard()
        self._toolbar.set_running(False)
        self._status_bar.hide_progress()
        self._title_bar.is_dirty = self._session.is_dirty
        self._current_frame_idx = -1
        data = self._session.project.data
        self._show_project(
            select_frames=not self._session.project.reference.source
            and not data.disabled_frame_indices
        )
        # Replace the image or scene of the previous project.
        if self._frames and self._current_frame_idx < 0:
            self._on_slider_frame_changed(0)
        if self._current_scene_id is None:
            if self._frames:
                self._center_stack.setCurrentWidget(self._preview)
            else:
                self._scene_coord.show_start_page()

    def _show_project(self, *, select_frames: bool = False) -> None:
        """Load the open project into all panels, optionally offering the frame selection."""
        # Clear the state left by the previously open project.
        self._frame_eta_cache = {}
        self._run_eta_frames = None
        self._run_eta_mean = None
        self._loaded_run_id = None
        self._selected_reference_path = None
        self._current_scene_id = None
        self._scene_slider_pos = {}
        proj_path = self._session.project_path
        name = proj_path.name
        self._title_bar.set_project_title(f"{name} — OpenFCD")

        proj = self._session.project
        repaired = False
        if proj:
            repaired = _repair_optical_config(proj, self._session)
        frames: list[Path] = []
        ref_idx = -1
        if proj and proj.data.frames_dir:
            from openfcd.io.image import scan_frames

            frames = scan_frames(proj.data.frames_dir, proj.data.pattern)

            if frames and select_frames:
                self._select_frames(proj, proj_path, frames)
            if proj.reference.source:
                for i, f in enumerate(frames):
                    if f.name == proj.reference.source:
                        ref_idx = i
                        break

        self._frames = frames
        self._auto_mask_flow.open_project(
            proj_path,
            frame_paths=frames,
            disabled_indices=(proj.data.disabled_frame_indices if proj else ()),
        )
        self._properties.image_properties_panel.set_mask_mode(
            str(getattr(proj.mask, "mode", "manual")) if proj else "manual"
        )
        reference_images = _project_reference_images(proj_path, proj) if proj else []

        runs = self._run_tree_items()
        self._sim_tree.populate_from_session(
            project_name=name.replace(".ofcd", ""),
            frames=frames,
            ref_index=ref_idx,
            reference_images=reference_images,
            runs=runs,
        )
        self._sim_tree.set_frame_mask_states(self._auto_mask_flow.frame_states)

        if proj and proj.data.disabled_frame_indices:
            for idx in proj.data.disabled_frame_indices:
                self._sim_tree.set_frame_disabled(idx, True)

        self._sim_tree.populate_scenes(self._session.scenes)

        self._preview.setup_slider(len(frames))
        self._populate_compute_panel_from_project()

        if proj:
            self._properties.import_panel.set_info(
                proj.data.frames_dir or "",
                proj.data.pattern,
                len(frames),
            )

        if frames:
            frame_msg = f"{len(frames)} frames"
        else:
            pattern = proj.data.pattern if proj else "Img*.jpg"
            frame_msg = f'0 frames — pattern "{pattern}" matched nothing'
        self._status_bar.set_items(
            [
                "Ready",
                frame_msg,
                "Optical defaults repaired" if repaired else "",
            ]
        )

        ann = self._session.annotation
        panel = self._properties.image_properties_panel
        if ann.roi.is_empty:
            panel.set_roi(0, 0, 0, 0)
        else:
            roi = ann.roi
            panel.set_roi(int(roi.x), int(roi.y), int(roi.width), int(roi.height))
            self._preview.show_roi(int(roi.y), int(roi.x), int(roi.height), int(roi.width))
        total_masks = len(ann.polygons) + sum(len(v) for v in ann.frame_polygons.values())
        panel.set_mask_status(
            f"{total_masks} mask{'s' if total_masks != 1 else ''} defined"
            if total_masks
            else "No masks"
        )

        # Restore the recorded run. Projects from older versions may lack
        # ui_state.last_run_id, and its run folder may have been removed. Fall back
        # to the last run by name that has results.h5 and remember it.
        last_run_id = self._session.last_run_id
        if self._session.project_path:
            results_path = (
                self._session.project_path / "runs" / last_run_id / "results.h5"
                if last_run_id
                else None
            )
            if results_path is None or not results_path.exists():
                if self._session.store:
                    for run in reversed(self._session.store.list_runs()):
                        candidate = str(run.get("run_id", ""))
                        candidate_path = (
                            self._session.project_path / "runs" / candidate / "results.h5"
                        )
                        if candidate and candidate_path.exists():
                            last_run_id = candidate
                            self._session.store.last_run_id = candidate
                            self._session.save()
                            break
                    else:
                        # No run has results: clear the stale pointer.
                        self._session.store.last_run_id = None
                        self._session.save()
                        last_run_id = None
            if last_run_id:
                self._load_run_results(
                    last_run_id,
                    eager_summary=False,
                    eager_frame_cache=False,
                )
                self._ensure_default_result_scenes(last_run_id)
                self._select_initial_result_scene(last_run_id)

    def _select_frames(self, proj, project_dir: Path, frames: list[Path]) -> None:
        """Let the user choose the frames to compute; disable the others and save.

        All frames stay in the frame list, so that frame indices stored in the
        project keep their meaning.
        """
        from openfcd.gui.dialogs.image_picker import ImagePickerDialog

        picker = ImagePickerDialog(self, frames=frames, unchecked=proj.data.disabled_frame_indices)
        if picker.exec() != ImagePickerDialog.DialogCode.Accepted:
            return
        selected = set(picker.selected_frames)
        if picker.auto_ref_enabled and selected:
            self._auto_build_reference(
                proj=proj,
                project_dir=project_dir,
                frames=[path for path in frames if path in selected],
                reducer=picker.auto_ref_reducer,
            )
        proj.data.disabled_frame_indices = [
            i
            for i, path in enumerate(frames)
            if path not in selected or path.name == proj.reference.source
        ]
        self._session.save()

    def _ensure_default_result_scenes(self, run_id: str) -> None:
        """Add default result scenes for a run that lacks them.

        A project run from the CLI has ``results.h5`` but no saved scenes. Only
        frame indices are read here; η arrays are loaded on demand.
        """
        if not self._session.project_path:
            return
        self.__dict__.setdefault("_run_result_loader", RunResultLoader())
        frame_indices = self._run_result_loader.list_frame_indices(
            self._session.project_path,
            run_id,
        )
        if not frame_indices:
            return

        from openfcd.io.scene import SceneSpec, SceneType

        def _kind(spec) -> str:
            value = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
            return str(value)

        # A repeated run may cover other frames than the one before it.
        for spec in self._session.scenes:
            if str(spec.run_id or "") != str(run_id):
                continue
            if spec.id == SceneCoordinator._sample_eta_scene_id(run_id):
                frames = SceneCoordinator._uniform_sample(frame_indices, limit=24)
            elif spec.id in {"auto-eta-map", "auto-rms-map"}:
                frames = frame_indices
            else:
                continue
            if list(spec.frame_indices) != list(frames):
                self._session.update_scene(spec.model_copy(update={"frame_indices": frames}))

        existing_ids = {spec.id for spec in self._session.scenes}
        existing_kinds = {
            _kind(spec) for spec in self._session.scenes if str(spec.run_id or "") == str(run_id)
        }

        def _unique_scene_id(base: str) -> str:
            if base not in existing_ids:
                existing_ids.add(base)
                return base
            idx = 2
            while f"{base}-{idx}" in existing_ids:
                idx += 1
            scene_id = f"{base}-{idx}"
            existing_ids.add(scene_id)
            return scene_id

        created_at = datetime.now(UTC).isoformat()
        defaults = []
        sample_scene_id = SceneCoordinator._sample_eta_scene_id(run_id)
        if sample_scene_id not in existing_ids:
            defaults.append(
                SceneSpec(
                    id=_unique_scene_id(sample_scene_id),
                    name=f"η Samples — {run_id}",
                    type=SceneType.ETA_MAP,
                    frame_indices=SceneCoordinator._uniform_sample(frame_indices, limit=24),
                    created_at=created_at,
                    run_id=run_id,
                )
            )
        if SceneType.ETA_MAP.value not in existing_kinds:
            defaults.append(
                SceneSpec(
                    id=_unique_scene_id("auto-eta-map"),
                    name="η Map — latest run",
                    type=SceneType.ETA_MAP,
                    frame_indices=frame_indices,
                    created_at=created_at,
                    run_id=run_id,
                )
            )
        if SceneType.RMS.value not in existing_kinds:
            defaults.append(
                SceneSpec(
                    id=_unique_scene_id("auto-rms-map"),
                    name="RMS — latest run",
                    type=SceneType.RMS,
                    frame_indices=frame_indices,
                    created_at=created_at,
                    run_id=run_id,
                )
            )
        if not defaults:
            return
        for spec in defaults:
            self._session.add_scene(spec)
        self._session.save()
        missing_counts = self._compute_missing_counts(run_id)
        self._sim_tree.populate_scenes(self._session.scenes, missing_counts)
        self._status_bar.set_items(
            [
                "Ready",
                f"{len(frame_indices)} result frames",
                f"{len(defaults)} default result scene(s) added",
            ]
        )

    def _select_initial_result_scene(self, run_id: str) -> None:
        """Select the preferred result scene after opening a run.

        Does nothing if a scene is already selected. Selection goes through the
        normal scene handler; no η arrays are read here.
        """
        if self._current_scene_id or not self._session.scenes:
            return

        def _kind(spec) -> str:
            value = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
            return str(value)

        sample_scene_id = SceneCoordinator._sample_eta_scene_id(run_id)
        ordered_types = {"eta_map": 1, "rms": 2, "profile": 3}
        candidates = [
            spec
            for spec in self._session.scenes
            if not spec.run_id or str(spec.run_id) == str(run_id)
        ]
        if not candidates:
            return
        spec = sorted(
            candidates,
            key=lambda s: (
                0 if str(s.run_id or "") == str(run_id) else 1,
                0 if s.id == sample_scene_id else 1,
                ordered_types.get(_kind(s), 99),
            ),
        )[0]
        if not hasattr(self._sim_tree, "find_scene_item"):
            return
        item = self._sim_tree.find_scene_item(spec.id)
        if item is None:
            return

        was_blocked = False
        if hasattr(self._sim_tree, "blockSignals"):
            was_blocked = self._sim_tree.blockSignals(True)
        try:
            self._sim_tree.setCurrentItem(item)
        finally:
            if hasattr(self._sim_tree, "blockSignals"):
                self._sim_tree.blockSignals(was_blocked)
        self._scene_coord.on_node_selected("scene_item")
        self._status_bar.set_items(
            [
                "Ready",
                f"Showing results: {spec.name}",
            ]
        )

    def _run_tree_items(self) -> list[dict[str, str]]:
        if not self._session.has_project or self._session.store is None:
            return []
        items: list[dict[str, str]] = []
        for run in self._session.store.list_runs():
            run_id = str(run.get("run_id") or run.get("id") or "")
            if not run_id:
                continue
            raw_status = str(run.get("status", ""))
            status = self._normalise_run_status(raw_status)
            detail_parts = [raw_status] if raw_status and raw_status != status else []
            backend = run.get("execution_backend")
            if backend:
                detail_parts.append(str(backend))
            items.append(
                {
                    "id": run_id,
                    "status": status,
                    "detail": " · ".join(detail_parts),
                }
            )
        return items

    def _on_delete_runs(self, run_ids: list[str]) -> None:
        """Permanently delete the selected runs after confirmation."""
        if not self._session.has_project or self._session.store is None:
            return
        managed = {
            str(run.get("run_id") or run.get("id") or "") for run in self._session.store.list_runs()
        }
        selected = sorted({str(run_id) for run_id in run_ids if str(run_id) in managed})
        if not selected:
            return
        if self._run_ctrl.is_running and "run-latest" in selected:
            QMessageBox.warning(
                self,
                "Run in Progress",
                "The results of the active run cannot be deleted. "
                "Wait for the run to finish or cancel it first.",
            )
            return

        project_path = self._session.project_path
        total_bytes = (
            sum(_directory_size_bytes(project_path / "runs" / run_id) for run_id in selected)
            if project_path is not None
            else 0
        )
        selected_set = set(selected)
        dependent_scenes = [
            spec for spec in self._session.scenes if str(spec.run_id or "") in selected_set
        ]
        shown = selected[:10]
        run_lines = "\n".join(f"  • {run_id}" for run_id in shown)
        if len(selected) > len(shown):
            run_lines += f"\n  • … and {len(selected) - len(shown)} more"
        scene_note = (
            f"\n\n{len(dependent_scenes)} linked Scene(s) will remain in the project "
            "but their deleted result data will no longer be available."
            if dependent_scenes
            else ""
        )
        reply = QMessageBox.warning(
            self,
            "Permanently delete Run results?",
            f"This will permanently delete {len(selected)} Run(s) "
            f"({_format_file_size(total_bytes)}):\n\n"
            f"{run_lines}"
            f"{scene_note}\n\n"
            "Auto Mask annotations are separate and will not be deleted.\n"
            "This action cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            deleted = self._session.store.delete_runs(selected)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, "Delete Run failed", str(exc))
            return
        if not deleted:
            return

        deleted_set = set(deleted)
        if getattr(self, "_loaded_run_id", None) in deleted_set:
            self._frame_eta_cache.clear()
            self._run_eta_frames = None
            self._run_eta_mean = None
            self._loaded_run_id = None
            self._preview.clear_eta_overlay()
            self._toolbar.set_preview_available(False)
            self._toolbar.set_preview_on(False)

        self._sim_tree.populate_runs(self._run_tree_items())
        if not self._scene_coord.reload_shown_scene():
            item = self._sim_tree.currentItem()
            if item is not None and item.data(0, ROLE_NODE_TYPE) == NodeType.RUNS:
                self._properties.show_figure_properties("runs")
                self._scene_coord.show_start_page()
        remaining = len(self._session.store.list_runs())
        self._status_bar.set_items(
            [
                "Ready",
                f"Deleted {len(deleted)} Run(s)",
                f"{remaining} remaining",
            ]
        )

    @staticmethod
    def _normalise_run_status(status: str) -> str:
        value = str(status).strip().lower()
        if value in {"ok", "done", "success", "succeeded", "complete", "completed"}:
            return "done"
        if value in {"fail", "failed", "error"}:
            return "failed"
        if value in {"pending", "running", "cancelled", "canceled"}:
            return value
        return value or "pending"

    def _auto_build_reference(
        self,
        proj: object,
        project_dir: Path,
        frames: list[Path],
        reducer: str,
    ) -> None:
        """Build a reference image from the frames and save it in the project."""
        from openfcd.core.reference_builder import build_reference_from_paths

        if len(frames) < 5:
            QMessageBox.warning(
                self,
                "Build Reference",
                f"A stable mean needs at least 5 frames; only {len(frames)} are selected.",
            )
        progress = QProgressDialog(
            f"Building reference ({reducer} of {len(frames)} frames)...",
            None,
            0,
            0,
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.show()
        QApplication.processEvents()
        try:
            ref_img = build_reference_from_paths(frames, reducer=reducer)  # type: ignore[arg-type]
            out_npy = Path(project_dir) / "reference_built.npy"
            out_jpg = Path(project_dir) / "reference_built.jpg"
            np.save(out_npy, ref_img)
            # The 8-bit JPG is the tree thumbnail and the name stored in
            # reference.source; load_reference_source prefers the sibling .npy,
            # which keeps full float precision.
            # load_gray() returns float64 in [0, 1] for RGB inputs (rgb2gray)
            # but [0, 255] for 8-bit grayscale inputs, so scale accordingly to
            # avoid a saturated white image.
            import warnings as _warnings

            from skimage.io import imsave as _imsave

            arr = ref_img.astype(np.float64, copy=False)
            arr_u8 = (
                np.clip(arr * 255.0, 0.0, 255.0)
                if float(arr.max(initial=0.0)) <= 1.0 + 1e-6
                else np.clip(arr, 0.0, 255.0)
            ).astype(np.uint8)
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                _imsave(str(out_jpg), arr_u8)
            self._set_reference_source("build", "reference_built.jpg")
            proj.reference.build_params = {  # type: ignore[union-attr]
                "reducer": reducer,
                "n": len(frames),
                "stride": 1,
                "explicit": True,
            }
            self._session.save()
            self._status_bar.set_items(
                [
                    f"Auto-built reference: {reducer} of {len(frames)} frames",
                ]
            )
        finally:
            progress.close()

    def _on_session_dirty(self) -> None:
        self._title_bar.is_dirty = self._session.is_dirty

    def _on_session_saved(self) -> None:
        self._title_bar.is_dirty = self._session.is_dirty

    # Run events
    # Each stage reports progress in 0..1, mapped onto its slice of the bar so
    # that a fast Preprocess does not reach 100 % before Compute starts.
    _STAGE_RANGES = {
        "preprocess": (0.0, 0.05),
        "compute": (0.05, 0.95),
        "postprocess": (0.95, 1.0),
    }

    def _on_stage_event(self, event) -> None:
        stage = getattr(event, "stage", "unknown") or "unknown"
        progress = getattr(event, "progress", None)
        frame = getattr(event, "frame", None)

        lo, hi = self._STAGE_RANGES.get(stage.lower(), (0.0, 1.0))
        if progress is None:
            # Info events carry no progress: hold the bar at the stage floor.
            global_pct = int(lo * 100)
        else:
            local = max(0.0, min(1.0, float(progress)))
            global_pct = int((lo + (hi - lo) * local) * 100)

        self._status_bar.set_progress(global_pct)
        label_pct = f"{global_pct}%"
        if frame is not None:
            self._status_bar.set_items(["Running", stage, f"frame {frame}", label_pct])
        else:
            self._status_bar.set_items(["Running", stage, label_pct])

    def _compute_missing_counts(self, run_id: str) -> dict[str, int]:
        """Map scene ID to its number of frames missing from results.h5, if any."""
        self.__dict__.setdefault("_run_result_loader", RunResultLoader())
        return self._run_result_loader.compute_missing_counts(
            self._session.project_path, run_id, self._session.scenes
        )

    def _load_run_results(
        self,
        run_id: str,
        *,
        eager_summary: bool = True,
        eager_frame_cache: bool = True,
    ) -> None:
        """Load the results.h5 of a run into the window state.

        ``eager_summary`` reads the mean η and ``eager_frame_cache`` the per-frame
        η arrays, unless they exceed the size limit of the loader.
        """
        self.__dict__.setdefault("_run_result_loader", RunResultLoader())
        bundle = self._run_result_loader.load(
            self._session.project_path,
            run_id,
            self._frames,
            load_summary=eager_summary,
            load_frame_cache=eager_frame_cache,
        )
        if bundle is None:
            return
        self._apply_run_result_bundle(bundle)

    def _apply_run_result_bundle(self, bundle: RunResultBundle) -> None:
        """Store a loaded run bundle and refresh the preview."""
        self._loaded_run_id = bundle.run_id
        self._run_eta_frames = bundle.eta_frames
        self._run_eta_mean = bundle.eta_mean
        for idx, eta in bundle.frame_index_to_eta.items():
            if 0 <= idx < len(self._frames):
                self._frame_eta_cache[idx] = eta

        if self._run_eta_frames is not None:
            self._toolbar.set_preview_available(True)
            self._toolbar.set_preview_on(True)
            self._reapply_run_eta()

    def _on_run_finished(self, run_id: str) -> None:
        self._toolbar.set_running(False)
        self._status_bar.hide_progress()
        self._session.refresh_scenes(run_id)
        self._session.save()
        self._sim_tree.populate_runs(self._run_tree_items())
        self._sim_tree.populate_scenes(self._session.scenes, self._compute_missing_counts(run_id))
        self._ensure_default_result_scenes(run_id)
        self._load_run_results(run_id)
        self._show_new_results()
        self._status_bar.set_items(["Ready", "Run complete"])

    def _show_new_results(self) -> None:
        """Refresh the scene or run summary on display, or else show the preview."""
        if self.__dict__.get("_current_scene_id"):
            self._scene_coord.reload_shown_scene()
            return
        item = self._sim_tree.currentItem()
        if item is not None and item.data(0, ROLE_NODE_TYPE) == NodeType.RUN_ITEM:
            self._scene_coord.on_node_selected("run_item")
        elif self._run_eta_frames is not None:
            self._center_stack.setCurrentWidget(self._preview)

    def _reapply_run_eta(self) -> None:
        """Show or clear the η overlay for the current frame.

        The per-frame cache takes priority over the loaded run stack. Follows the
        toolbar Preview, Overlap and Colorbar toggles.
        """
        preview_on = self._toolbar.preview_on() if hasattr(self._toolbar, "preview_on") else False
        if not preview_on:
            self._preview.clear_eta_overlay()
            return

        eta = None

        # A fresh single-frame result takes priority over older run data.
        if self._current_frame_idx in self._frame_eta_cache:
            eta = self._frame_eta_cache[self._current_frame_idx]

        if eta is None and (
            self._run_eta_frames is not None
            and 0 <= self._current_frame_idx < self._run_eta_frames.shape[0]
        ):
            candidate = self._run_eta_frames[self._current_frame_idx]
            if not np.all(np.isnan(candidate)):
                eta = candidate

        # No fallback to eta_mean: showing the aggregate for a frame without a
        # result would make that frame look incorrectly computed.

        if eta is None:
            self._preview.clear_eta_overlay()
            return

        overlap = self._toolbar.overlap_on() if hasattr(self._toolbar, "overlap_on") else True
        if hasattr(self._toolbar, "colorbar_on") and hasattr(self._preview, "set_colorbar"):
            self._preview.set_colorbar(self._toolbar.colorbar_on())
        self._preview.show_eta_overlay(np.asarray(eta), show_overlap=overlap)

    def _auto_mask_report_record(self, frame_name: str) -> dict | None:
        if not self._session.project_path:
            return None
        report_path = self._session.project_path / "annotations" / "auto_mask_report.json"
        if not report_path.exists():
            return None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        for rec in report.get("frames", []):
            if rec.get("frame") == frame_name:
                return rec
        return None

    def _format_auto_mask_status(self, frame_name: str, has_polygon: bool) -> str:
        rec = self._auto_mask_report_record(frame_name)
        if rec is None:
            return "Body polygon" if has_polygon else "Unset"
        if rec.get("confirmed"):
            label = "Confirmed"
        elif rec.get("needs_review"):
            label = "Needs review"
        elif rec.get("source") == "anchor":
            label = "Anchor"
        elif rec.get("source") == "propagated":
            label = "Propagated"
        else:
            label = str(rec.get("source") or "Unset").replace("_", " ").title()
        confidence = rec.get("confidence")
        fit_mode = rec.get("fit_mode_applied") or rec.get("fit_mode_requested")
        if fit_mode:
            label = f"{label}/{fit_mode}"
        if confidence is None:
            return label
        try:
            return f"{label} ({float(confidence):.2f})"
        except (TypeError, ValueError):
            return label

    def _refresh_current_annotation_overlay(self) -> None:
        panel = self._properties.image_properties_panel
        if not self._session.has_project or self._current_frame_idx < 0:
            panel.set_mask_status("Not set")
            panel.set_auto_mask_status("Unset")
            return
        if self._current_frame_idx >= len(self._frames):
            panel.set_mask_status("Not set")
            panel.set_auto_mask_status("Unset")
            return

        frame = self._frames[self._current_frame_idx]
        ann = self._session.annotation
        self._preview.clear_mask_overlay()
        dilate_px = self._body_padding_px()
        panel.set_dilate_effective_px(dilate_px)
        raw_shown = False
        try:
            from openfcd.io.auto_mask_store import AutoMaskStore

            store = AutoMaskStore(self._session.project_path)
            workflow = store.load_workflow() or {}
            active = store.load_active() or {}
            run_id = _select_auto_mask_overlay_run(
                workflow,
                active,
                frame.name,
            )
            if run_id:
                mask_frame = store.read_frame(str(run_id), frame.name)
                manifest = store.load_manifest(str(run_id))
                fit = manifest.get("fit", {}) or {}
                from openfcd.pipeline.robot_mask import fit_auto_mask_for_compute

                compute_mask, _ = fit_auto_mask_for_compute(
                    mask_frame.robot_mask,
                    fit_mode=str(fit.get("mode") or "edge"),
                    box_method=str(fit.get("box_method") or "min_area_rect"),
                )
                self._preview.show_binary_mask(
                    mask_frame.robot_mask,
                    dilate_px=dilate_px,
                    compute_mask=compute_mask,
                )
                panel.set_auto_mask_status(
                    f"{mask_frame.source}/{mask_frame.visibility} "
                    f"({mask_frame.confidence:.2f}); "
                    f"{fit.get('mode', 'edge')} + {dilate_px}px margin"
                )
                raw_shown = True
        except (OSError, KeyError, RuntimeError, ValueError):
            pass
        polygon = resolve_body_polygon_for_frame(
            ann, frame_idx=self._current_frame_idx, frame_name=frame.name
        )
        if polygon is None:
            panel.set_mask_status("Not set")
            if not raw_shown:
                panel.set_auto_mask_status(self._format_auto_mask_status(frame.name, False))
            return

        vertices = polygon.tolist()
        mode_label = "Body Box" if len(vertices) == 4 else "Body Edge"
        panel.set_mask_status(f"{mode_label}: {len(vertices)} pts")
        if raw_shown:
            return
        panel.set_auto_mask_status(self._format_auto_mask_status(frame.name, True))
        self._preview.show_mask(vertices, dilate_px=dilate_px)

    def _body_padding_px(self) -> int:
        """Return the body mask padding in px, or 0 until the image scale is measured."""
        scale = self._image_scale.px_per_mm(self._session)
        return body_padding_px(self._session.annotation, scale)

    def _on_image_scale_measured(self) -> None:
        # Redrawing the overlay would discard points already placed.
        if self._preview._view._mode == AnnotationMode.NONE:
            self._refresh_current_annotation_overlay()

    def _on_run_failed(self, error: str) -> None:
        self._toolbar.set_running(False)
        self._status_bar.hide_progress()
        self._sim_tree.populate_runs(self._run_tree_items())
        # The previous results are still in place; make them available again.
        if self._loaded_run_id:
            self._load_run_results(self._loaded_run_id)
        if "cancel" in error.lower():
            self._status_bar.set_items(["Cancelled"])
        else:
            self._status_bar.set_items(["Failed", error[:60]])
            QMessageBox.warning(self, "Run Failed", error)

    def _on_cancel(self) -> None:
        """Cancel whichever computation is currently running."""
        self._compute_queue.clear()
        if self._frame_runner.is_running:
            self._frame_runner.cancel()
            self._status_bar.set_items(["Cancelling", "frame computation"])
            return
        if self._auto_mask_flow.is_running:
            self._auto_mask_flow.cancel()
            self._status_bar.set_items(["Cancelling", "Auto Mask"])
            return
        if self._run_ctrl.is_running:
            self._run_ctrl.cancel()
            self._status_bar.set_items(["Cancelling", "run"])

    # Actions
    def _on_open(self) -> None:
        start_dir = self._prefs.last_project_dir or ""
        path = QFileDialog.getExistingDirectory(self, "Open .ofcd Project", start_dir)
        if path:
            self._open_project_path(path)

    def _open_project_path(self, path: str) -> None:
        if not self._can_leave_project():
            return
        try:
            self._session.open_project(path)
        except Exception as err:
            QMessageBox.warning(self, "Open Failed", str(err))
            return
        self._record_recent_project(path)

    def _record_recent_project(self, path: str) -> None:
        proj_path = Path(path)
        self._prefs.add_recent_project(str(proj_path))
        if proj_path.parent.exists():
            self._prefs.last_project_dir = str(proj_path.parent)

    def _on_new(self) -> None:
        from openfcd.gui.dialogs.new_project_wizard import NewProjectWizard

        if not self._can_leave_project():
            return
        wizard = NewProjectWizard(self, prefs=self._prefs)
        if wizard.exec() == NewProjectWizard.DialogCode.Accepted:
            target_dir = Path(wizard.project_location) / f"{wizard.project_name}.ofcd"
            if target_dir.exists():
                reply = QMessageBox.question(
                    self,
                    "Project Exists",
                    f"A project already exists at\n{target_dir}\n\n"
                    "Replace it? Everything in that folder will be permanently deleted.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
                try:
                    import shutil

                    shutil.rmtree(target_dir)
                except Exception as err:
                    QMessageBox.warning(self, "Replace Failed", str(err))
                    return
            try:
                project_dir = self._session.new_project(
                    name=wizard.project_name,
                    location=wizard.project_location,
                    image_folder=wizard.image_folder,
                    file_pattern=wizard.file_pattern,
                    optical_preset=wizard.optical_preset,
                    pattern_period_mm=wizard.pattern_period_mm,
                    glass_thickness_mm=wizard.glass_thickness_mm,
                    fluid_depth_mm=wizard.fluid_depth_mm,
                )
                self._record_recent_project(str(project_dir))
            except Exception as err:
                QMessageBox.warning(self, "Create Failed", str(err))

    def _on_run(self) -> None:
        if self._frame_runner.is_running:
            self._status_bar.set_items(["Running", "A frame is still being computed"])
            return
        if not self._can_compute():
            return

        self._sync_compute_panel_to_project()
        if not self._ensure_optical_config_ready(interactive=True):
            return
        self._session.save()  # the run reads the project from disk

        workers_str = self._properties.compute_panel._workers.text().strip()
        workers = _parse_workers_value(workers_str)
        if workers is None:
            self._status_bar.set_items(["Error", f"Invalid workers value: {workers_str}"])
            return

        # A new run invalidates all cached overlays, single-frame results
        # included; otherwise frame navigation shows stale results.
        self._frame_eta_cache.clear()
        self._run_eta_frames = None
        self._run_eta_mean = None
        self._preview.clear_eta_overlay()

        self._toolbar.set_running(True)
        self._status_bar.set_items(["Running", "Initializing..."])
        self._status_bar.show_progress(0, 100)

        self._run_ctrl.start_run(
            str(self._session.project_path),
            workers=workers,
            disabled_indices=self._sim_tree.disabled_indices,
            frame_paths=tuple(self._frames),
            session_controller=self._session,
        )

    # Annotation handlers
    def _on_start_roi(self) -> None:
        self._center_stack.setCurrentWidget(self._preview)
        self._preview.start_roi_mode()
        self._status_bar.set_items(["ROI mode", "Click two opposite corners; Esc cancels"])

    def _on_start_mask(self) -> None:
        """Enter four-point body box drawing mode on the preview."""
        self._center_stack.setCurrentWidget(self._preview)
        self._preview.start_mask_mode()
        self._status_bar.set_items(
            ["Body Box", "Click FL → FR → BR → BL; right click undo; Esc cancel"]
        )

    def _on_start_edge(self) -> None:
        """Enter multi-point body edge drawing mode on the preview."""
        self._center_stack.setCurrentWidget(self._preview)
        self._preview.start_edge_mode()
        self._status_bar.set_items(
            [
                "Body Edge",
                "Left click points; right click/Enter/double click finish; Esc cancel",
            ]
        )

    def _on_redraw_current_mask(self) -> None:
        """Start redrawing the current frame's mask with the selected annotation tool."""
        self._mask_redraw_in_progress = True
        self._auto_mask_manual_edit_pending = False
        self._preview.clear_mask_overlay()
        annotation_mode = self._properties.image_properties_panel.auto_mask_annotation_mode()
        if annotation_mode == "edge":
            self._on_start_edge()
            self._status_bar.set_items(
                [
                    "Trace body edge",
                    "Left click along the contour; right click or Enter finishes",
                ]
            )
        else:
            self._on_start_mask()
            self._status_bar.set_items(
                [
                    "Draw four-point body box",
                    "Click FL → FR → BR → BL; the fourth point finishes automatically",
                ]
            )

    def _on_cancel_drawing(self) -> None:
        self._preview.cancel_annotation()
        self._status_bar.set_items(["Ready", "Drawing cancelled"])

    def _on_annotation_cancelled(self) -> None:
        if self._mask_redraw_in_progress:
            self._mask_redraw_in_progress = False
            self._refresh_current_annotation_overlay()

    def _navigate_to_frame_name(self, frame_name: str) -> None:
        for index, path in enumerate(self._frames):
            if path.name == frame_name:
                self._sim_tree.select_frame(index)
                self._preview.set_slider_value(index)
                self._auto_mask_flow.set_current_frame(frame_name)
                return

    def _on_mask_mode_changed(self, mode: str) -> None:
        if mode == "manual":
            self._set_project_mask_mode("manual")
            self._status_bar.set_items(["Manual Mask", "Per-frame polygon mode"])
            return
        self._on_auto_mask_start_or_continue()

    def _on_auto_mask_start_or_continue(self) -> None:
        if not self._session.has_project or not self._session.project_path:
            QMessageBox.warning(self, "Auto Mask", "Open a .ofcd project first.")
            return
        try:
            workflow = self._auto_mask_flow.workflow
            if workflow.get("status") in {None, "idle", "accepted", "failed"}:
                self._auto_mask_flow.prepare(frame_paths=self._frames)
            else:
                target = self._auto_mask_flow.next_required_frame()
                if target is None:
                    self._status_bar.set_items(
                        ["Auto Mask", f"Workflow state: {workflow.get('status', 'idle')}"]
                    )
            self._properties.image_properties_panel.set_mask_mode("auto")
        except Exception as err:
            QMessageBox.warning(self, "Auto Mask", str(err))

    def _on_auto_mask_next(self) -> None:
        target = self._auto_mask_flow.next_required_frame()
        if target is None:
            self._status_bar.set_items(["Auto Mask", "No unresolved suggested/review frames"])

    def _on_auto_mask_confirm(self) -> None:
        status = str(self._auto_mask_flow.workflow.get("status", "idle"))
        if status != "review_required":
            self._on_auto_mask_mark("present")
            return
        if not self._auto_mask_manual_edit_pending:
            try:
                start, end = self._auto_mask_flow.acknowledge_current_review_interval()
                self._status_bar.set_items(
                    [
                        "Auto Mask",
                        f"Flagged range {start + 1}–{end + 1} accepted without re-running SAM2",
                    ]
                )
            except Exception as err:
                QMessageBox.warning(self, "Auto Mask review", str(err))
            return
        self._auto_mask_manual_edit_pending = False
        self._on_auto_mask_mark("present", navigate=False)
        self._on_auto_mask_infer()

    def _on_auto_mask_mark(self, visibility: str, *, navigate: bool = True) -> None:
        try:
            if visibility in {"absent", "skipped"}:
                if self._session.has_project and 0 <= self._current_frame_idx < len(self._frames):
                    frame_name = self._frames[self._current_frame_idx].name
                    self._session.annotation.frame_polygons.pop(frame_name, None)
                    self._session.mark_dirty()
                    self._preview.clear_mask_overlay()
                self._session.flush_annotation_to_disk()
            if visibility in {"present", "partial"}:
                self._session.flush_annotation_to_disk()
            self._auto_mask_flow.mark_current(
                visibility,
                manual_override=self._auto_mask_flow.candidate_run_id is not None,
            )
            if navigate:
                self._auto_mask_flow.next_required_frame()
            label = {
                "present": "Mask confirmed",
                "partial": "Visible part confirmed; frame marked partly outside",
                "absent": "Body marked outside the image",
                "skipped": "Frame skipped",
            }.get(visibility, visibility)
            self._status_bar.set_items(["Auto Mask", label])
        except Exception as err:
            QMessageBox.warning(self, "Auto Mask annotation", str(err))

    def _on_auto_mask_infer(self) -> None:
        if not self._session.project:
            return
        if self._run_ctrl.is_running or self._frame_runner.is_running:
            QMessageBox.information(
                self,
                "Computation in Progress",
                "Wait for the computation to finish or cancel it before you start Auto Mask.",
            )
            return
        try:
            self._session.flush_annotation_to_disk()
            # The annotation tool also fixes the mask geometry: box prompts give
            # box masks for FCD, edge prompts keep the SAM2 contour.
            fit_mode = self._properties.image_properties_panel.auto_mask_annotation_mode()
            self._session.project.mask.auto_fit_mode = fit_mode
            if fit_mode == "box":
                self._session.project.mask.auto_box_method = "min_area_rect"
            self._session.mark_dirty()
            self._session.save()
            parent = self._auto_mask_flow.candidate_run_id
            frame_range = self._auto_mask_flow.current_reinference_range() if parent else None
            self._auto_mask_flow.start_candidate_inference(
                backend="sam2",
                fit_mode=fit_mode,
                box_method=self._session.project.mask.auto_box_method,
                parent_run_id=parent if frame_range is not None else None,
                frame_range=frame_range,
            )
        except Exception as err:
            QMessageBox.warning(self, "Auto Mask inference", str(err))

    def _on_auto_mask_accept(self) -> None:
        try:
            self._auto_mask_flow.accept_candidate()
        except Exception as err:
            QMessageBox.warning(self, "Accept Auto Mask", str(err))

    def _on_auto_mask_busy_changed(self, busy: bool) -> None:
        self._toolbar.set_running(bool(busy))
        if busy:
            self._status_bar.show_busy()
        else:
            self._status_bar.hide_progress()

    def _on_auto_mask_candidate_completed(self, summary: dict) -> None:
        self._session.reload_body_polygons()
        self._session.save()
        self._refresh_current_annotation_overlay()
        self._status_bar.set_items(
            [
                "Auto Mask candidate",
                str(summary.get("candidate_run_id", "")),
                f"{summary.get('needs_review_count', 0)} frames to review",
            ]
        )

    def _on_auto_mask_candidate_accepted(self, run_id: str) -> None:
        self._refresh_current_annotation_overlay()
        self._status_bar.set_items(["Auto Mask accepted", run_id])

    def _set_project_mask_mode(self, mode: str) -> None:
        if not self._session.project:
            return
        self._session.project.mask.mode = mode
        self._session.mark_dirty()
        self._session.save()
        self._properties.image_properties_panel.set_mask_mode(mode)

    def _on_auto_mask_progress(self, pct: int, label: str) -> None:
        self._properties.image_properties_panel.set_auto_mask_progress(pct, label)
        self._status_bar.show_progress(pct)
        self._status_bar.set_items(["Auto Mask", label, f"{pct}%"])

    def _on_auto_mask_failed(self, error: str) -> None:
        if "cancel" in error.lower():
            self._status_bar.set_items(["Cancelled", "Auto Mask"])
        else:
            self._status_bar.set_items(["Auto Mask failed", error[:80]])
            QMessageBox.warning(self, "Auto Mask failed", error)

    def _on_clear_annotation(self) -> None:
        """Clear the overlays, the ROI and the current frame's body polygon."""
        self._preview.clear_overlays()
        panel = self._properties.image_properties_panel
        panel.set_roi(0, 0, 0, 0)
        panel.set_mask_status("Not set")
        panel.set_auto_mask_status("Unset")

        if self._session.has_project:
            ann = self._session.annotation
            ann.roi.x = 0
            ann.roi.y = 0
            ann.roi.width = 0
            ann.roi.height = 0

            if self._current_frame_idx >= 0:
                fpath = self._frames[self._current_frame_idx]
                ann.frame_polygons.pop(fpath.name, None)

            self._session.mark_dirty()

        self._status_bar.set_items(["Ready", "Annotations cleared"])

    def _on_roi_completed(self, row0: int, col0: int, h: int, w: int) -> None:
        self._properties.image_properties_panel.set_roi(col0, row0, w, h)
        if self._session.has_project:
            ann = self._session.annotation
            ann.roi.x = float(col0)
            ann.roi.y = float(row0)
            ann.roi.width = float(w)
            ann.roi.height = float(h)
            self._session.mark_dirty()

        self._status_bar.set_items(
            [
                "ROI set",
                f"({col0}, {row0}) {w}×{h}",
            ]
        )

    def _on_mask_completed(self, verts: list, fwd: list) -> None:
        """Store a four-point body box; vertices are (row, col) in px."""
        was_redraw = self._mask_redraw_in_progress
        self._mask_redraw_in_progress = False
        self._auto_mask_manual_edit_pending = was_redraw
        self._properties.image_properties_panel.set_mask_status(
            f"Body Box: 4 pts, fwd=[{fwd[0]:.2f}, {fwd[1]:.2f}]"
        )
        self._properties.image_properties_panel.set_auto_mask_status("Anchor (manual)")
        if self._session.has_project and self._current_frame_idx >= 0:
            fpath = self._frames[self._current_frame_idx]
            ann = self._session.annotation

            from openfcd.io.annotation import PolygonData

            poly = PolygonData(vertices=[[float(r), float(c)] for r, c in verts], label="body")
            ann.frame_polygons[fpath.name] = [poly]
            self._session.mark_dirty()

            self._preview.show_mask(verts, dilate_px=self._body_padding_px())

        self._status_bar.set_items(
            [
                "Body Box set",
                f"4 vertices, forward=({fwd[0]:.2f}, {fwd[1]:.2f})",
            ]
        )
        if was_redraw and self._auto_mask_flow.workflow.get("status") == "review_required":
            self._apply_auto_mask_correction()

    def _on_edge_completed(self, verts: list) -> None:
        """Store a multi-point body edge polygon; vertices are (row, col) in px."""
        was_redraw = self._mask_redraw_in_progress
        self._mask_redraw_in_progress = False
        self._auto_mask_manual_edit_pending = was_redraw
        self._properties.image_properties_panel.set_mask_status(f"Body Edge: {len(verts)} pts")
        self._properties.image_properties_panel.set_auto_mask_status("Anchor (manual)")
        if self._session.has_project and self._current_frame_idx >= 0:
            fpath = self._frames[self._current_frame_idx]
            ann = self._session.annotation

            from openfcd.io.annotation import PolygonData

            poly = PolygonData(vertices=[[float(r), float(c)] for r, c in verts], label="body")
            ann.frame_polygons[fpath.name] = [poly]
            self._session.mark_dirty()

            self._preview.show_mask(verts, dilate_px=self._body_padding_px())

        self._status_bar.set_items(["Body Edge set", f"{len(verts)} vertices"])
        if was_redraw and self._auto_mask_flow.workflow.get("status") == "review_required":
            self._apply_auto_mask_correction()

    def _apply_auto_mask_correction(self) -> None:
        """Save a mask correction and re-run inference on the interval around the frame."""
        self._auto_mask_manual_edit_pending = False
        try:
            self._on_auto_mask_mark("present", navigate=False)
            self._on_auto_mask_infer()
        except Exception as err:
            QMessageBox.warning(self, "Auto Mask correction", str(err))

    def _on_dilate_changed(self, value: float) -> None:
        if self._session.has_project:
            self._session.annotation.dilate_cells = value
            self._session.mark_dirty()
            self._refresh_current_annotation_overlay()

    def _on_highpass_sigma_changed(self, value: float) -> None:
        """Store the high-pass sigma (px); it applies from the next computation."""
        if self._session.has_project:
            self._session.project.process.highpass_sigma_px = float(value)
            self._session.mark_dirty()

    def _on_taper_alpha_changed(self, value: float) -> None:
        """Store the taper alpha (0 selects the Moisan periodic decomposition)."""
        if self._session.has_project:
            self._session.project.process.taper.alpha = float(value)
            self._properties.compute_panel._taper_alpha.setText(f"{value:g}")
            self._session.mark_dirty()

    def _on_edge_nan_changed(self, value: float) -> None:
        if self._session.has_project:
            self._session.project.process.edge_nan_mm = float(value)
            self._properties.compute_panel._edge_nan.setText(f"{value:g}")
            self._session.mark_dirty()

    def _on_small_hole_fill_changed(self, value: float) -> None:
        if self._session.has_project:
            self._session.project.process.small_hole_fill_radius_mm = float(value)
            self._session.mark_dirty()

    def _on_point_placed(self, idx: int, row: int, col: int) -> None:
        if idx < 4:
            mask_labels = {0: "FL 1/4", 1: "FR 2/4", 2: "BR 3/4", 3: "BL 4/4"}
            label = mask_labels.get(idx, f"{idx + 1}")
        else:
            label = f"Vertex {idx + 1}"
        self._status_bar.set_items(
            [
                f"Point {label}",
                f"({row}, {col})",
            ]
        )

    # Delegating shims. Tests may build MainWindow with ``__new__``, bypassing
    # ``__init__`` and the Qt C++ object, so the controllers are created on
    # demand (parent-less when the window cannot act as a Qt parent).
    def _ensure_controllers(self) -> None:
        from PyQt6.QtCore import QObject as _Q

        def _mk(cls):
            try:
                return cls(self)
            except RuntimeError:
                o = cls.__new__(cls)
                _Q.__init__(o)
                o._main = self
                return o

        self.__dict__.setdefault("_scene_coord", _mk(SceneCoordinator))
        self.__dict__.setdefault("_exporter", _mk(ExportController))

    def _export_current_view_png(self) -> None:
        self._ensure_controllers()
        self._exporter.export_current_view_png()

    def _on_scene_changed(self, spec) -> None:
        self._ensure_controllers()
        self._scene_coord.on_scene_changed(spec)

    def _on_viz_apply(self, params: dict) -> None:
        self._ensure_controllers()
        self._scene_coord.on_viz_apply(params)

    def _persist_scene(self, spec) -> None:
        self._ensure_controllers()
        self._scene_coord.persist_scene(spec)
