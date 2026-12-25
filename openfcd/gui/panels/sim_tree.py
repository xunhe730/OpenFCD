"""Project tree of images, runs and scenes, filled from session state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, auto
from pathlib import Path

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon
from PyQt6.QtWidgets import QMenu, QTreeWidget, QTreeWidgetItem

from openfcd.gui import tokens
from openfcd.gui.icons import (
    ICON_CHECK_CIRCLE,
    ICON_ERROR,
    ICON_PHOTO,
    ICON_PHOTO_LIBRARY,
    ICON_PIE_CHART,
    ICON_SCHEDULE,
    ICON_SPEED,
    ICON_STAR,
    get_icon,
)
from openfcd.io.scene import SceneSpec


class NodeType(Enum):
    """Kind of a tree node, stored under ``UserRole`` for routing."""

    ROOT = auto()
    IMAGES = auto()  # parent of the image nodes
    REFERENCE_IMAGE = auto()  # read-only embedded reference image
    IMAGE_FRAME = auto()
    RUNS = auto()
    RUN_ITEM = auto()
    SCENES = auto()
    SCENE_ITEM = auto()


# Item data roles
ROLE_NODE_TYPE = Qt.ItemDataRole.UserRole
ROLE_DATA = Qt.ItemDataRole.UserRole + 1  # frame index, run id, scene id or reference dict
ROLE_MUTED = Qt.ItemDataRole.UserRole + 2

# Label, icon and color token (or fixed color) of each frame mask state
_MASK_STATES = {
    "suggested": ("annotate", ICON_SCHEDULE, "#8B5CF6"),
    "manual_anchor": ("anchor", ICON_STAR, "#3B82F6"),
    "manual_override": ("override", ICON_STAR, "#3B82F6"),
    "inferred_pass": ("mask ok", ICON_CHECK_CIRCLE, "SUCCESS"),
    "accepted": ("accepted", ICON_CHECK_CIRCLE, "SUCCESS"),
    "needs_review": ("review", ICON_SCHEDULE, "WARNING"),
    "failed": ("failed", ICON_ERROR, "ERROR"),
    "absent": ("absent", ICON_PHOTO, "TEXT_MUTED"),
    "skipped": ("skipped", ICON_PHOTO, "TEXT_MUTED"),
}


class SimTree(QTreeWidget):
    """Tree of the project's images, runs and scenes.

    ``node_selected`` carries the lower-case :class:`NodeType` name of the current
    item. The ``*_requested`` signals report context menu actions; the tree does
    not change the project itself.
    """

    _AUTO_EXPAND_FRAME_LIMIT = 250

    node_selected = pyqtSignal(str)
    set_reference_requested = pyqtSignal(int)  # frame index
    set_reference_path_requested = pyqtSignal(str)  # image path
    approve_reference_candidate_requested = pyqtSignal(str)  # candidate id
    build_full_sequence_reference_requested = pyqtSignal()
    import_single_reference_requested = pyqtSignal()
    assess_active_reference_requested = pyqtSignal()
    compute_frame_requested = pyqtSignal(int)
    frame_disabled_requested = pyqtSignal(int)
    frame_enabled_requested = pyqtSignal(int)
    # Batch variants, emitted from the context menu of a multi-selection
    frames_disabled_requested = pyqtSignal(list)
    frames_enabled_requested = pyqtSignal(list)
    frames_compute_requested = pyqtSignal(list)
    runs_delete_requested = pyqtSignal(list)
    new_scene_requested = pyqtSignal(str)  # scene type
    delete_scene_requested = pyqtSignal(str)  # scene id
    duplicate_scene_requested = pyqtSignal(str)  # scene id
    export_scene_requested = pyqtSignal(str)  # scene id
    reveal_scene_requested = pyqtSignal(str)  # scene id

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._frames: list[Path] = []
        self._ref_index: int = -1
        self._disabled_indices: set[int] = set()
        self._frame_items_by_index: dict[int, QTreeWidgetItem] = {}
        self._frame_mask_states: dict[str, dict] = {}
        self._images_parent: QTreeWidgetItem | None = None
        self._images_frames_populated = False
        self._setup_ui()
        tokens.on_theme_changed(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self) -> None:
        self.setStyleSheet(self._style())
        self._recolor_muted_items(self.invisibleRootItem())
        self._refresh_image_rows()

    def _recolor_muted_items(self, parent_item: QTreeWidgetItem) -> None:
        for i in range(parent_item.childCount()):
            child = parent_item.child(i)
            if child.data(0, ROLE_MUTED):
                child.setForeground(0, QColor(tokens.TEXT_MUTED))
            self._recolor_muted_items(child)

    def _setup_ui(self) -> None:
        self.setFixedWidth(280)
        self.setMinimumWidth(280)
        self.setHeaderHidden(True)
        self.setIndentation(14)
        self.setAnimated(True)
        self.setUniformRowHeights(True)
        self.setSelectionBehavior(self.SelectionBehavior.SelectRows)
        # Shift and Ctrl/Cmd multi-selection drives the batch actions.
        self.setSelectionMode(self.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._on_context_menu)
        self.currentItemChanged.connect(self._on_selection_changed)
        self.itemExpanded.connect(self._on_item_expanded)

    def _style(self) -> str:
        t = tokens
        return f"""
            QTreeWidget {{
                background: {t.BG_SECONDARY};
                border: none;
                color: {t.TEXT_PRIMARY};
                font-family: {t.FONT_UI};
                font-size: 12px;
                outline: none;
            }}
            QTreeWidget::item {{
                height: 24px;
                padding: 0 4px;
                border-left: 2px solid transparent;
            }}
            QTreeWidget::item:selected {{
                background: {t.SELECTION_BG};
                color: {t.TEXT_PRIMARY};
                border-left: 2px solid {t.ACCENT_CLAY};
            }}
            QTreeWidget::item:hover:!selected {{
                background: {t.BORDER_SUBTLE};
            }}
        """

    # Population

    def populate(self, project_name: str = "No project open") -> None:
        """Reset the tree to an empty project."""
        self.clear()
        self._frames = []
        self._ref_index = -1
        self._disabled_indices = set()
        self._frame_items_by_index = {}
        self._frame_mask_states = {}
        self._images_parent = None
        self._images_frames_populated = False
        self._build_skeleton(project_name)

    def populate_from_session(
        self,
        project_name: str,
        frames: list[Path],
        ref_index: int = -1,
        reference_images: list[dict[str, str]] | None = None,
        runs: list[dict] | None = None,
        scenes: list[dict] | None = None,
    ) -> None:
        """Rebuild the tree from session state.

        Disabled frames and mask states are cleared; apply them again
        afterwards.
        """
        previous_updates = self.updatesEnabled()
        self.setUpdatesEnabled(False)
        self.blockSignals(True)
        try:
            self.clear()
            self._frames = frames
            self._ref_index = ref_index
            self._disabled_indices = set()
            self._frame_items_by_index = {}
            self._frame_mask_states = {}
            references = reference_images or []
            self._images_parent = None
            self._images_frames_populated = False

            root = self._make_item(project_name, NodeType.ROOT)
            self.addTopLevelItem(root)
            root.setExpanded(True)  # has no effect on an item outside the tree

            # Images
            image_count = (
                f"{len(frames)} + {len(references)} imported" if references else str(len(frames))
            )
            img_node = self._make_item(
                f"Images ({image_count})",
                NodeType.IMAGES,
                icon=get_icon(ICON_PHOTO_LIBRARY),
            )
            root.addChild(img_node)
            self._images_parent = img_node

            for reference in references:
                img_node.addChild(self._make_reference_item(reference))
            if len(frames) <= self._AUTO_EXPAND_FRAME_LIMIT:
                self._populate_image_frames(img_node)
                img_node.setExpanded(True)
            elif frames:
                placeholder = self._make_item(
                    f"Expand to load {len(frames)} frames…",
                    NodeType.IMAGE_FRAME,
                    data=None,
                    muted=True,
                )
                placeholder.setData(0, ROLE_NODE_TYPE, NodeType.IMAGES)
                img_node.addChild(placeholder)
                img_node.setExpanded(False)

            # Runs
            run_list = runs or []
            runs_node = self._make_item(
                f"Runs ({len(run_list)})",
                NodeType.RUNS,
                icon=get_icon(ICON_SPEED),
            )
            root.addChild(runs_node)
            runs_node.setExpanded(True)

            for run in run_list:
                rid = run.get("id", "unknown")
                status = run.get("status", "")
                icon_map = {
                    "done": ICON_CHECK_CIRCLE,
                    "failed": ICON_ERROR,
                    "pending": ICON_SCHEDULE,
                }
                icon_name = icon_map.get(status, ICON_SCHEDULE)
                item = self._make_item(rid, NodeType.RUN_ITEM, data=rid, icon=get_icon(icon_name))
                detail = run.get("detail", "")
                if detail:
                    sub = self._make_item(detail, NodeType.RUN_ITEM, muted=True, data=rid)
                    item.addChild(sub)
                runs_node.addChild(item)

            # Scenes
            scene_list = scenes or []
            scenes_node = self._make_item(
                f"Scenes ({len(scene_list)})",
                NodeType.SCENES,
                icon=get_icon(ICON_PIE_CHART),
            )
            root.addChild(scenes_node)
            scenes_node.setExpanded(True)

            for scn in scene_list:
                sid = scn.get("id", "")
                label = scn.get("label", sid)
                item = self._make_item(label, NodeType.SCENE_ITEM, data=sid)
                scenes_node.addChild(item)
        finally:
            self.blockSignals(False)
            self.setUpdatesEnabled(previous_updates)

    def _build_skeleton(self, project_name: str) -> None:
        """Add the root node of an empty project."""
        root = self._make_item(project_name, NodeType.ROOT)
        self.addTopLevelItem(root)

    @contextmanager
    def _replacing_children(self, parent: QTreeWidgetItem) -> Iterator[None]:
        """Remove the rows of a section and let the caller add new ones.

        The current row stays current if a new row has its run or scene ID;
        otherwise the section node becomes current. ``node_selected`` is not
        emitted, because removing rows would announce arbitrary other rows.
        """
        current = self.currentItem()
        was_inside = False
        current_id = None
        item = current
        while item is not None and not was_inside:
            item = item.parent()
            was_inside = item is parent
        if was_inside:
            current_id = current.data(0, ROLE_DATA)
        was_blocked = self.blockSignals(True)
        try:
            parent.takeChildren()
            yield
            if was_inside:
                rows = (parent.child(i) for i in range(parent.childCount()))
                self.setCurrentItem(
                    next((row for row in rows if row.data(0, ROLE_DATA) == current_id), parent)
                )
        finally:
            self.blockSignals(was_blocked)

    def populate_runs(self, runs: list[dict] | None = None) -> None:
        """Replace the run rows, leaving images and scenes untouched."""
        runs_parent = self._find_or_create_parent("Runs")
        with self._replacing_children(runs_parent):
            self._add_run_rows(runs_parent, runs)
        runs_parent.setExpanded(True)

    def _add_run_rows(self, runs_parent: QTreeWidgetItem, runs: list[dict] | None) -> None:
        run_list = runs or []
        runs_parent.setText(0, f"Runs ({len(run_list)})")
        runs_parent.setData(0, ROLE_NODE_TYPE, NodeType.RUNS)
        runs_parent.setIcon(0, get_icon(ICON_SPEED))
        for run in run_list:
            rid = run.get("id", "unknown")
            status = run.get("status", "")
            icon_map = {
                "done": ICON_CHECK_CIRCLE,
                "failed": ICON_ERROR,
                "pending": ICON_SCHEDULE,
            }
            item = self._make_item(
                rid,
                NodeType.RUN_ITEM,
                data=rid,
                icon=get_icon(icon_map.get(status, ICON_SCHEDULE)),
            )
            detail = run.get("detail", "")
            if detail:
                item.addChild(
                    self._make_item(
                        detail,
                        NodeType.RUN_ITEM,
                        muted=True,
                        data=rid,
                    )
                )
            runs_parent.addChild(item)

    def _make_item(
        self,
        text: str,
        node_type: NodeType,
        *,
        data: object = None,
        muted: bool = False,
        icon: QIcon | None = None,
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([text])
        if icon is not None:
            item.setIcon(0, icon)
            item.setSizeHint(0, QSize(20, 20))
        item.setData(0, ROLE_NODE_TYPE, node_type)
        item.setData(0, ROLE_DATA, data)
        item.setData(0, ROLE_MUTED, muted)
        if muted:
            item.setForeground(0, QColor(tokens.TEXT_MUTED))
        return item

    def _make_reference_item(self, reference: dict[str, str]) -> QTreeWidgetItem:
        item = self._make_item(reference["label"], NodeType.REFERENCE_IMAGE, data=reference)
        item.setSizeHint(0, QSize(20, 20))
        self._refresh_reference_visual(item)
        item.setToolTip(
            0,
            str(
                reference.get("tooltip")
                or "Reference image stored in the project. It is not computed as a frame."
            ),
        )
        return item

    def _refresh_reference_visual(self, item: QTreeWidgetItem) -> None:
        """Redraw the label, icon and color of an imported reference image."""
        reference = item.data(0, ROLE_DATA) or {}
        is_current = bool(reference.get("is_current", False))
        label = reference.get("label") or Path(str(reference.get("path", ""))).name
        item.setText(0, label + ("  [ACTIVE]" if is_current else ""))
        item.setIcon(0, get_icon(ICON_STAR if is_current else ICON_PHOTO))
        item.setForeground(0, QColor(tokens.ACCENT_CLAY if is_current else tokens.TEXT_PRIMARY))

    def _make_frame_item(self, index: int, fpath: Path) -> QTreeWidgetItem:
        item = self._make_item(
            fpath.name, NodeType.IMAGE_FRAME, data=index, icon=get_icon(ICON_PHOTO)
        )
        self._frame_items_by_index[index] = item
        self._refresh_frame_visual(index)
        return item

    def _populate_image_frames(self, img_node: QTreeWidgetItem | None = None) -> None:
        if self._images_frames_populated:
            return
        img_node = img_node or self._images_parent
        if img_node is None:
            return
        existing_refs = [
            img_node.child(i)
            for i in range(img_node.childCount())
            if img_node.child(i).data(0, ROLE_NODE_TYPE) == NodeType.REFERENCE_IMAGE
        ]
        while img_node.childCount() > 0:
            img_node.removeChild(img_node.child(0))
        for ref_item in existing_refs:
            img_node.addChild(ref_item)
        self._frame_items_by_index = {}
        img_node.addChildren(
            [self._make_frame_item(i, fpath) for i, fpath in enumerate(self._frames)]
        )
        self._images_frames_populated = True

    def _on_item_expanded(self, item: QTreeWidgetItem) -> None:
        if item.data(0, ROLE_NODE_TYPE) == NodeType.IMAGES:
            self._populate_image_frames(item)

    # Scene population

    def _find_or_create_parent(self, label: str) -> QTreeWidgetItem:
        """Return the section node whose text starts with *label*, creating it if absent.

        Search the children of the first top-level item, then that item, then
        all top-level items.
        """
        root = self.topLevelItem(0)
        if root is not None:
            for i in range(root.childCount()):
                child = root.child(i)
                if child.text(0).startswith(label):
                    return child
            if root.text(0).startswith(label):
                return root
        for i in range(self.topLevelItemCount()):
            tli = self.topLevelItem(i)
            if tli.text(0).startswith(label):
                return tli
        item = QTreeWidgetItem([label])
        if root is not None:
            root.addChild(item)
        else:
            self.addTopLevelItem(item)
        return item

    def populate_scenes(
        self,
        scenes: list[SceneSpec],
        missing_counts: dict[str, int] | None = None,
    ) -> None:
        """Replace the child nodes of the Scenes section.

        Args:
            scenes: scenes to display.
            missing_counts: number of frames per scene id that are absent from
                the loaded run. A non-zero count adds a badge to the label and a
                warning to the tooltip.
        """
        scenes_parent = self._find_or_create_parent("Scenes")
        scenes_parent.setText(0, f"Scenes ({len(scenes)})")
        with self._replacing_children(scenes_parent):
            self._add_scene_rows(scenes_parent, scenes, missing_counts)
        scenes_parent.setExpanded(True)

    @staticmethod
    def _add_scene_rows(
        scenes_parent: QTreeWidgetItem,
        scenes: list[SceneSpec],
        missing_counts: dict[str, int] | None,
    ) -> None:
        for spec in scenes:
            missing = (missing_counts or {}).get(spec.id, 0)
            total = len(spec.frame_indices)
            label = spec.name
            if missing > 0:
                label = f"{spec.name}  [{missing}/{total} missing]"
            item = QTreeWidgetItem(scenes_parent)
            item.setText(0, label)
            item.setData(0, ROLE_DATA, spec.id)
            item.setData(0, ROLE_NODE_TYPE, NodeType.SCENE_ITEM)
            created = spec.created_at[:10] if spec.created_at else "—"
            type_str = spec.type.value if hasattr(spec.type, "value") else str(spec.type)
            run_str = spec.run_id if spec.run_id else "—"
            tooltip = f"[{type_str.upper()}] {total} frames · created {created} · run: {run_str}"
            if missing > 0:
                tooltip += f"\n⚠ {missing} frames not in latest Run"
            item.setToolTip(0, tooltip)

    def find_scene_item(self, scene_id: str) -> QTreeWidgetItem | None:
        scenes_parent = self._find_or_create_parent("Scenes")
        for i in range(scenes_parent.childCount()):
            child = scenes_parent.child(i)
            if child.data(0, ROLE_DATA) == scene_id:
                return child
        return None

    @staticmethod
    def _reveal_label() -> str:
        import sys

        if sys.platform == "darwin":
            return "Reveal in Finder"
        if sys.platform == "win32":
            return "Show in Explorer"
        return "Open Folder"

    def _add_reference_library_actions(self, menu: QMenu) -> None:
        """Add the reference image actions to *menu*."""
        build = menu.addAction("Build Full-sequence Candidate")
        build.setToolTip(
            "Needs a reviewed mask for every frame. The result is used only after you approve it."
        )
        build.triggered.connect(
            lambda _checked=False: self.build_full_sequence_reference_requested.emit()
        )
        import_ref = menu.addAction("Import Single Image…")
        import_ref.triggered.connect(
            lambda _checked=False: self.import_single_reference_requested.emit()
        )
        assess = menu.addAction("Assess Active Reference")
        assess.triggered.connect(
            lambda _checked=False: self.assess_active_reference_requested.emit()
        )

    # Context menu

    def _on_context_menu(self, pos) -> None:
        item = self.itemAt(pos)
        if item is None:
            return

        node_type = item.data(0, ROLE_NODE_TYPE)
        if node_type is None:
            return

        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        menu.setStyleSheet(f"""
            QMenu {{
                background-color: {tokens.BG_PRIMARY};
                color: {tokens.TEXT_PRIMARY};
                border: 1px solid {tokens.BORDER_SUBTLE};
                font-family: {tokens.FONT_UI};
                font-size: 12px;
            }}
            QMenu::item:selected {{
                background-color: {tokens.ACCENT_CLAY};
                color: white;
            }}
        """)

        if node_type == NodeType.IMAGES:
            self._add_reference_library_actions(menu)
        elif node_type == NodeType.REFERENCE_IMAGE:
            reference = item.data(0, ROLE_DATA) or {}
            path = str(reference.get("path", ""))
            if not path:
                return
            candidate_id = str(reference.get("candidate_id", ""))
            review_status = str(reference.get("review_status", ""))
            if candidate_id and review_status != "approved":
                act_approve = menu.addAction("Approve Candidate for Activation…")
                act_approve.triggered.connect(
                    lambda *_a, selected=candidate_id: (
                        self.approve_reference_candidate_requested.emit(selected)
                    )
                )
                act_ref = menu.addAction("Set as Reference")
                act_ref.setEnabled(False)
                act_ref.setToolTip("Approve this candidate first.")
            else:
                act_ref = menu.addAction("Set as Reference")
                act_ref.triggered.connect(
                    lambda *_a, selected=path: self.set_reference_path_requested.emit(selected)
                )
        elif node_type == NodeType.IMAGE_FRAME:
            frame_idx = item.data(0, ROLE_DATA)
            if frame_idx is None:
                return
            # Right-clicking an unselected row acts on that frame alone.
            selected_idxs = self.selected_frame_indices()
            if frame_idx not in selected_idxs:
                selected_idxs = [frame_idx]
            is_batch = len(selected_idxs) > 1

            if is_batch:
                # A reference is a single frame.
                act_ref = menu.addAction("Set as Reference")
                act_ref.setEnabled(False)
                act_compute = menu.addAction(f"Compute {len(selected_idxs)} Frames")
                act_compute.triggered.connect(
                    lambda *_a, idxs=list(selected_idxs): self.frames_compute_requested.emit(idxs)
                )
                menu.addSeparator()
                # Offer Enable only when every selected frame is disabled.
                all_disabled = all(i in self._disabled_indices for i in selected_idxs)
                if all_disabled:
                    act = menu.addAction(f"Enable {len(selected_idxs)} Frames")
                    act.triggered.connect(
                        lambda *_a, idxs=list(selected_idxs): self.frames_enabled_requested.emit(
                            idxs
                        )
                    )
                else:
                    act = menu.addAction(f"Disable {len(selected_idxs)} Frames")
                    act.triggered.connect(
                        lambda *_a, idxs=list(selected_idxs): self.frames_disabled_requested.emit(
                            idxs
                        )
                    )
            else:
                act_ref = menu.addAction("Set as Reference")
                act_ref.triggered.connect(lambda: self.set_reference_requested.emit(frame_idx))
                act_compute = menu.addAction("Compute This Frame")
                act_compute.triggered.connect(lambda: self.compute_frame_requested.emit(frame_idx))
                menu.addSeparator()
                if frame_idx in self._disabled_indices:
                    act_enable = menu.addAction("Enable Frame")
                    act_enable.triggered.connect(
                        lambda: self.frame_enabled_requested.emit(frame_idx)
                    )
                else:
                    act_disable = menu.addAction("Disable Frame")
                    act_disable.triggered.connect(
                        lambda: self.frame_disabled_requested.emit(frame_idx)
                    )

        elif node_type == NodeType.RUN_ITEM:
            run_id = str(item.data(0, ROLE_DATA) or "")
            if not run_id:
                return
            selected_run_ids = self.selected_run_ids()
            if run_id not in selected_run_ids:
                selected_run_ids = [run_id]
            count = len(selected_run_ids)
            label = "Delete Run…" if count == 1 else f"Delete {count} Runs…"
            action = menu.addAction(label)
            action.triggered.connect(
                lambda *_a, ids=list(selected_run_ids): self.runs_delete_requested.emit(ids)
            )

        elif node_type == NodeType.SCENES:
            menu.addAction("New η Map", lambda: self.new_scene_requested.emit("eta_map"))
            menu.addAction("New Profile", lambda: self.new_scene_requested.emit("profile"))
            menu.addAction("New RMS", lambda: self.new_scene_requested.emit("rms"))

        elif node_type == NodeType.SCENE_ITEM:
            scene_id = item.data(0, ROLE_DATA)
            menu.addAction("Delete", lambda: self.delete_scene_requested.emit(scene_id))
            menu.addAction("Duplicate", lambda: self.duplicate_scene_requested.emit(scene_id))
            menu.addSeparator()
            menu.addAction("Export PNG…", lambda: self.export_scene_requested.emit(scene_id))
            menu.addSeparator()
            menu.addAction(
                self._reveal_label(), lambda sid=scene_id: self.reveal_scene_requested.emit(sid)
            )

        else:
            return

        menu.exec(self.viewport().mapToGlobal(pos))

    # Selection

    def selected_frame_indices(self) -> list[int]:
        """Return the sorted frame indices of the selected image rows."""
        out: list[int] = []
        for item in self.selectedItems():
            if item.data(0, ROLE_NODE_TYPE) == NodeType.IMAGE_FRAME:
                idx = item.data(0, ROLE_DATA)
                if idx is not None:
                    out.append(int(idx))
        return sorted(set(out))

    def selected_run_ids(self) -> list[str]:
        """Return the sorted unique run ids of the selected run rows."""
        out: list[str] = []
        for item in self.selectedItems():
            if item.data(0, ROLE_NODE_TYPE) != NodeType.RUN_ITEM:
                continue
            run_id = str(item.data(0, ROLE_DATA) or "")
            if run_id and run_id not in out:
                out.append(run_id)
        return sorted(out)

    def _on_selection_changed(
        self, current: QTreeWidgetItem | None, _prev: QTreeWidgetItem | None
    ) -> None:
        if current is None:
            return
        node_type = current.data(0, ROLE_NODE_TYPE)
        if node_type is None:
            key = current.text(0).lower()
        else:
            key = node_type.name.lower()
        self.node_selected.emit(str(key))

    # Reference marker

    def update_ref_mark(self, new_ref_index: int) -> None:
        """Mark frame *new_ref_index* as the reference and unmark imported references."""
        self._ref_index = new_ref_index
        self._mark_references(None)

    def update_reference_path_mark(self, path: str) -> None:
        """Mark the imported reference stored at *path* as active, and no other."""
        self._ref_index = -1
        self._mark_references(Path(path))

    def _mark_references(self, active_path: Path | None) -> None:
        """Redraw all image rows, with the imported reference *active_path* as active."""
        for item in self._reference_items():
            reference = dict(item.data(0, ROLE_DATA) or {})
            # Candidates share the file name of their preview, so compare full paths.
            reference["is_current"] = Path(str(reference.get("path", ""))) == active_path
            item.setData(0, ROLE_DATA, reference)
        self._refresh_image_rows()

    def _reference_items(self) -> list[QTreeWidgetItem]:
        parent = self._images_parent
        children = (
            [parent.child(i) for i in range(parent.childCount())] if parent is not None else []
        )
        return [c for c in children if c.data(0, ROLE_NODE_TYPE) == NodeType.REFERENCE_IMAGE]

    def _refresh_image_rows(self) -> None:
        """Redraw the label, icon and color of all reference and frame rows."""
        for item in self._reference_items():
            self._refresh_reference_visual(item)
        for index in self._frame_items_by_index:
            self._refresh_frame_visual(index)

    # Frame disable and enable

    @property
    def disabled_indices(self) -> frozenset[int]:
        return frozenset(self._disabled_indices)

    def set_frame_disabled(self, index: int, disabled: bool) -> None:
        if disabled:
            self._disabled_indices.add(index)
        else:
            self._disabled_indices.discard(index)
        self._refresh_frame_visual(index)

    def _refresh_frame_visual(self, index: int) -> None:
        """Redraw the label, icon and color of a frame row.

        The label lists every property that applies: reference, disabled and mask
        state. Icon and color show the first of disabled, reference and mask state.
        """
        frame_item = self._frame_items_by_index.get(index)
        if frame_item is None or not 0 <= index < len(self._frames):
            return
        frame_name = self._frames[index].name
        state = self._frame_mask_states.get(frame_name, {})
        display_state = str(state.get("display_state", ""))
        label, icon, color = _MASK_STATES.get(display_state, ("", ICON_PHOTO, "TEXT_PRIMARY"))
        is_reference = index == self._ref_index
        is_disabled = index in self._disabled_indices

        tags = []
        if is_reference:
            tags.append("ref")
        if is_disabled:
            tags.append("disabled")
        if label:
            tags.append(label)
        frame_item.setText(0, f"{frame_name}  [{' · '.join(tags)}]" if tags else frame_name)

        tooltip = str(state.get("tooltip") or display_state.replace("_", " "))
        if is_disabled:
            icon, color = ICON_PHOTO, "TEXT_MUTED"
            tooltip = (
                "Disabled: excluded from single-frame and full FCD compute. "
                f"Mask state: {label or 'unset'}."
            )
        elif is_reference:
            icon, color = ICON_STAR, "ACCENT_CLAY"
        frame_item.setToolTip(0, tooltip)
        frame_item.setIcon(0, get_icon(icon))
        frame_item.setData(0, ROLE_MUTED, is_disabled)
        frame_item.setForeground(0, QColor(getattr(tokens, color, color)))

    def set_frame_mask_states(self, states: dict[str, dict]) -> None:
        """Set the mask state of each frame, keyed by file name, and redraw the labels."""
        self._frame_mask_states = {str(name): dict(state) for name, state in states.items()}
        self._refresh_image_rows()

    def select_frame(self, index: int) -> None:
        if not (0 <= index < len(self._frames)):
            return
        if not self._images_frames_populated and self._images_parent is not None:
            self._images_parent.setExpanded(True)
            self._populate_image_frames(self._images_parent)
        item = self._frame_items_by_index.get(index)
        if item is not None:
            self.setCurrentItem(item)
            self.scrollToItem(item)
