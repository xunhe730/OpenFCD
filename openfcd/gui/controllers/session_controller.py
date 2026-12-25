"""Project lifecycle: create, open, save and close.

Persistence is delegated to ``FileSessionStore``; this module adds Qt signals
and dirty tracking.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from openfcd.geometry.optical import get_default_layers
from openfcd.io.annotation import (
    AnnotationSchema,
    ProfileLineData,
    WaveStatsConfig,
)
from openfcd.io.annotation import (
    load as load_annotation,
)
from openfcd.io.project import ProjectModel
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.inputs import find_reference_file


class SessionController(QObject):
    """Manage the open project session."""

    session_opened = pyqtSignal(str)  # project_path
    session_saved = pyqtSignal()
    session_modified = pyqtSignal()  # dirty state changed

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._store: FileSessionStore | None = None
        self._dirty = False
        # Cached reference image as (key, array), valid while the key matches
        # ``reference_key()``.
        self._ref_cache: tuple[tuple, object] | None = None

    def reference_key(self) -> tuple | None:
        """Identify the current reference image, including the state of its file.

        The key changes when another reference is chosen, when its file is
        rewritten and when another project is opened.
        """
        if self._store is None:
            return None
        project = self._store.project
        ref = project.reference
        path = find_reference_file(project, self._store._dir)
        stat = path.stat() if path is not None else None
        return (
            self._store._dir,
            project.data.frames_dir,
            project.data.pattern,
            ref.mode,
            ref.source,
            sorted((ref.build_params or {}).items()),
            path,
            (stat.st_mtime_ns, stat.st_size) if stat else None,
        )

    def get_cached_reference(self):
        """Return the cached reference image, or None if absent or stale."""
        if self._ref_cache is None:
            return None
        key, arr = self._ref_cache
        if key != self.reference_key():
            self._ref_cache = None
            return None
        return arr

    def cache_reference(self, arr, key: tuple) -> None:
        """Cache a reference image under the ``reference_key()`` it was loaded for."""
        self._ref_cache = (key, arr)

    def invalidate_reference_cache(self) -> None:
        self._ref_cache = None

    @property
    def project_path(self) -> Path | None:
        return self._store._dir if self._store else None

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def has_project(self) -> bool:
        return self._store is not None

    @property
    def store(self) -> FileSessionStore | None:
        return self._store

    @property
    def project(self) -> ProjectModel | None:
        return self._store.project if self._store else None

    @property
    def annotation(self) -> AnnotationSchema | None:
        return self._store.annotation if self._store else None

    @property
    def last_run_id(self) -> str | None:
        return self._store._last_run_id if self._store else None

    @last_run_id.setter
    def last_run_id(self, value: str | None) -> None:
        if self._store is not None:
            self._store._last_run_id = value
            self.mark_dirty()

    def new_project(
        self,
        name: str,
        location: str | Path,
        *,
        image_folder: str = "",
        file_pattern: str = "Img*.jpg",
        pattern_period_mm: float = 1.2,
        glass_thickness_mm: float = 3.0,
        fluid_depth_mm: float = 12.0,
        optical_preset: str = "custom",
    ) -> Path:
        """Create and open ``<name>.ofcd`` in ``location`` and return its path.

        Lengths are in mm. The current project is closed without saving.
        """
        loc = Path(location)
        project_dir = loc / f"{name}.ofcd"

        store = FileSessionStore.new(project_dir, name)

        proj = store.project
        proj.data.frames_dir = image_folder
        proj.data.pattern = file_pattern
        proj.geometry.pattern_period_mm = pattern_period_mm
        proj.geometry.optical_stack.preset = optical_preset  # type: ignore[assignment]
        proj.geometry.optical_stack.layers = get_default_layers(
            optical_preset,
            glass_thickness_mm=glass_thickness_mm,
            fluid_depth_mm=fluid_depth_mm,
        )
        store.save()

        self._replace_store(store)
        self.session_opened.emit(str(project_dir))
        return project_dir

    def open_project(self, project_path: str | Path) -> None:
        """Open a ``.ofcd`` folder, or the folder containing the given file.

        The current project is closed without saving.
        """
        path = Path(project_path)
        if not path.exists():
            raise FileNotFoundError(f"Project not found: {path}")

        if path.is_file():
            path = path.parent
        if not path.name.endswith(".ofcd"):
            raise ValueError(f"Not a .ofcd folder: {path}")

        self._replace_store(FileSessionStore.open(path))
        self.session_opened.emit(str(path))

    def _replace_store(self, store: FileSessionStore) -> None:
        if self._store is not None:
            self._store.close()
        self._store = store
        self._dirty = False
        self.invalidate_reference_cache()

    def reload_body_polygons(self) -> None:
        """Take over the body polygons that Auto Mask wrote to disk.

        Other unsaved changes of the annotation are kept.
        """
        if self._store is None:
            return
        saved = load_annotation(self._store._dir / "annotations" / "default.json")
        self._store.annotation.frame_polygons = saved.frame_polygons
        self.mark_dirty()

    def save(self) -> None:
        """Save the project, annotation and changed scenes to disk."""
        if self._store is None:
            return
        self._store.save()
        self._dirty = False
        self.session_saved.emit()

    def close(self) -> None:
        """Close the current project without saving."""
        if self._store is not None:
            self._store.close()
        self._store = None
        self._dirty = False
        self.invalidate_reference_cache()

    def mark_dirty(self) -> None:
        """Mark the session as having unsaved changes."""
        if not self._dirty:
            self._dirty = True
            self.session_modified.emit()

    @property
    def scenes(self) -> list:
        """Return the scenes of the open project, or an empty list."""
        if self._store is None:
            return []
        return self._store.scenes

    def add_scene(self, spec) -> None:
        if self._store is None:
            return
        self._store.add_scene(spec)
        self.mark_dirty()

    def update_scene(self, spec) -> None:
        if self._store is None:
            return
        self._store.update_scene(spec)
        self.mark_dirty()

    def remove_scene(self, scene_id: str) -> None:
        if self._store is None:
            return
        self._store.remove_scene(scene_id)
        self.mark_dirty()

    def flush_annotation_to_disk(self) -> Path | None:
        """Write the in-memory annotation to ``annotations/default.json``.

        Call on the main thread before a worker opens its own store, so that it
        reads the current state. Return the path written, or None if no project
        is open.
        """
        if self._store is None:
            return None
        return self._store.save_annotation()

    def refresh_scenes(self, run_id: str) -> None:
        """Record ``run_id`` as the last run and bind it to scenes that have no run."""
        if self._store is None:
            return
        self.last_run_id = run_id
        for spec in self._store.scenes:
            if spec.run_id is None:
                self.update_scene(spec.model_copy(update={"run_id": run_id}))

    def update_wave_stats_config(self, config: WaveStatsConfig) -> None:
        """Replace ``wave_stats`` on the live annotation and mark the session dirty."""
        if self._store is None:
            return
        ann = self._store.annotation
        ann.wave_stats = config
        self.mark_dirty()

    def set_profile_line(self, line: ProfileLineData) -> None:
        """Set ``profile_line`` on the live annotation and mark the session dirty."""
        if self._store is None:
            return
        ann = self._store.annotation
        ann.profile_line = line
        self.mark_dirty()
