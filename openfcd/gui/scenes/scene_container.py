"""Container that routes each scene type to its view widget."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QSizePolicy, QStackedWidget, QVBoxLayout, QWidget

from openfcd.gui.scenes.scene_view_placeholder import SceneViewPlaceholder


class SceneContainer(QWidget):
    """Stack of scene views; the type-specific ones are created on first use."""

    scene_changed = pyqtSignal(object)

    def __init__(self, parent=None, session_controller=None) -> None:
        super().__init__(parent)
        self._session_controller = session_controller
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack, 1)

        self._placeholder = SceneViewPlaceholder()
        self._stack.addWidget(self._placeholder)

        self._eta_map_view = None
        self._profile_view = None
        self._rms_view = None
        self._scene_id: str | None = None

    def _ensure_eta_map_view(self):
        if self._eta_map_view is None:
            from openfcd.gui.scenes.eta_map_scene import EtaMapSceneView

            self._eta_map_view = EtaMapSceneView()
            self._stack.addWidget(self._eta_map_view)
        return self._eta_map_view

    def _ensure_profile_view(self):
        if self._profile_view is None:
            # The session's in-memory annotation keeps unsaved edits across scene
            # switches; reading it from disk would discard them.
            from openfcd.gui.scenes.profile_scene import ProfileSceneView

            self._profile_view = ProfileSceneView(session_controller=self._session_controller)
            self._profile_view.scene_changed.connect(self.scene_changed.emit)
            self._stack.addWidget(self._profile_view)
        return self._profile_view

    def _ensure_rms_view(self):
        if self._rms_view is None:
            from openfcd.gui.scenes.rms_scene import RmsSceneView

            self._rms_view = RmsSceneView()
            self._rms_view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._stack.addWidget(self._rms_view)
        return self._rms_view

    def _show_widget(self, widget: QWidget) -> None:
        self._stack.setCurrentWidget(widget)

    def show_scene(self, spec, project_path: Path, slider_pos: int | None = None) -> None:
        """Load ``spec`` into the view for its type, or show the placeholder.

        ``slider_pos`` is the initial frame slider position. A scene that is already
        shown keeps its current position.
        """
        from openfcd.io.scene import SceneType

        scene_id = None if spec is None else spec.id
        if scene_id is not None and scene_id == self._scene_id:
            shown_pos = self.current_slider_value()
            slider_pos = slider_pos if shown_pos is None else shown_pos
        self._scene_id = scene_id
        if spec is None:
            self._placeholder.set_scene("—", "—", "No scene selected", 0)
            self._show_widget(self._placeholder)
            return
        if spec.type == SceneType.ETA_MAP:
            view = self._ensure_eta_map_view()
            view.load(spec, project_path, slider_pos)
            self._show_widget(view)
        elif spec.type == SceneType.PROFILE:
            view = self._ensure_profile_view()
            view.set_preferred_frame_pos(slider_pos)
            view.load(spec, project_path)
            self._show_widget(view)
        elif spec.type == SceneType.RMS:
            view = self._ensure_rms_view()
            view.load(spec, project_path)
            self._show_widget(view)
        else:
            self._placeholder.set_scene(spec.id, spec.type, spec.name, len(spec.frame_indices))
            self._show_widget(self._placeholder)

    def apply_viz(self, params: dict) -> None:
        current = self._stack.currentWidget()
        if hasattr(current, "apply_viz"):
            current.apply_viz(params)

    def export_context(self) -> dict:
        current = self._stack.currentWidget()
        if hasattr(current, "export_context"):
            return current.export_context()
        return {}

    def current_slider_value(self) -> int | None:
        current = self._stack.currentWidget()
        if hasattr(current, "current_slider_value"):
            return int(current.current_slider_value())
        return None
