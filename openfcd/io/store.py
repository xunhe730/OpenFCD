"""Read and write ``.ofcd`` project directories."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from openfcd.io.annotation import (
    AnnotationSchema,
)
from openfcd.io.annotation import (
    load as load_annotation,
)
from openfcd.io.annotation import (
    save as save_annotation,
)
from openfcd.io.fingerprint import compute_fingerprint
from openfcd.io.project import ProjectModel
from openfcd.io.scene import delete_scene as _delete_scene
from openfcd.io.scene import load_scenes
from openfcd.io.scene import save_scene as _save_scene

_log = logging.getLogger(__name__)


def validate_run_id(run_id: str) -> str:
    """Return ``run_id`` if it names a folder directly inside ``runs/``.

    Raises:
        ValueError: If it is empty or contains a path.
    """
    if run_id in {"", ".", ".."} or "/" in run_id or "\\" in run_id or Path(run_id).name != run_id:
        raise ValueError(f"Invalid run ID: {run_id!r}")
    return run_id


def _digest(model: ProjectModel | AnnotationSchema) -> str:
    payload = json.dumps(
        model.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FileSessionStore:
    """Session on an ``.ofcd`` directory: project, annotation, scenes and runs."""

    def __init__(
        self,
        dir_path: Path,
        project: ProjectModel,
        annotation: AnnotationSchema | None = None,
        read_only: bool = False,
    ):
        self._dir = Path(dir_path)
        self._project = project
        self._annotation = annotation or AnnotationSchema()
        self._read_only = read_only
        self._last_run_id: str | None = None
        # State of the files as last read or written. Only parts changed since
        # then are saved, so that changes made by another process are kept.
        self._project_digest = _digest(project)
        self._annotation_digest: str | None = None
        self._saved_scene_order: list[str] | None = None
        self._scenes: list = []
        self._scenes_dirty: set[str] = set()

    @classmethod
    def new(cls, dir_path: str | Path, name: str) -> FileSessionStore:
        """Create a project skeleton in ``dir_path`` and return its store."""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        for sub in ("images", "annotations", "runs", "autosave", "exports"):
            (dir_path / sub).mkdir(exist_ok=True)

        project = ProjectModel(
            name=name,
            created=datetime.now(UTC).isoformat(),
            geometry={
                "pattern_period_mm": 1.2,
                "optical_stack": {"preset": "custom", "layers": []},
            },
            data={"frames_dir": ""},
        )
        project.to_yaml(dir_path / "project.yaml")
        session = {"scenes": {}, "ui_state": {}, "scenes_order": []}
        (dir_path / "session.json").write_text(json.dumps(session, indent=2))
        return cls(dir_path, project)

    @classmethod
    def open(cls, dir_path: str | Path, read_only: bool = False) -> FileSessionStore:
        """Open an existing project.

        A read-only store ignores :meth:`save` and refuses to record or delete runs.
        """
        dir_path = Path(dir_path)
        if not (dir_path / "project.yaml").is_file():
            raise FileNotFoundError(f"Not an OpenFCD project (no project.yaml): {dir_path}")
        project = ProjectModel.from_yaml(dir_path / "project.yaml")

        ann_path = dir_path / "annotations" / "default.json"
        if ann_path.exists():
            try:
                annotation = load_annotation(ann_path)
            except ValueError as exc:
                raise ValueError(f"Cannot read {ann_path}: {exc}") from exc
        else:
            annotation = AnnotationSchema()

        store = cls(dir_path, project, annotation, read_only)
        store._annotation_digest = _digest(annotation)

        scenes_dir = dir_path / "scenes"
        loaded_scenes = load_scenes(scenes_dir)
        session_data: dict = {}
        session_path = dir_path / "session.json"
        if session_path.exists():
            try:
                session_data = json.loads(session_path.read_text())
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                # A damaged session.json must not prevent opening the project.
                _log.warning(
                    "session.json at %s is unreadable (%s); using empty session.",
                    session_path,
                    exc,
                )
        store._last_run_id = session_data.get("ui_state", {}).get("last_run_id")
        scenes_order = session_data.get("scenes_order", [])
        id_to_spec = {s.id: s for s in loaded_scenes}
        ordered = [id_to_spec[sid] for sid in scenes_order if sid in id_to_spec]
        unordered = [s for s in loaded_scenes if s.id not in set(scenes_order)]
        store._scenes = ordered + unordered
        store._saved_scene_order = [s.id for s in store._scenes]
        return store

    def save(self) -> None:
        """Write the session state and any changes to project, annotation and scenes."""
        if self._read_only:
            return
        yaml_path = self._dir / "project.yaml"
        project_digest = _digest(self._project)
        if project_digest != self._project_digest or not yaml_path.exists():
            tmp = yaml_path.with_suffix(".yaml.tmp")
            self._project.to_yaml(tmp)
            os.replace(tmp, yaml_path)
            self._project_digest = project_digest

        self.save_annotation()

        scenes_dir = self._dir / "scenes"
        for spec in self._scenes:
            if spec.id in self._scenes_dirty:
                _save_scene(spec, scenes_dir)
        self._scenes_dirty.clear()

        session_path = self._dir / "session.json"
        try:
            session_data = json.loads(session_path.read_text()) if session_path.exists() else {}
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            # A damaged session.json must not block saving; it is rewritten below.
            _log.warning(
                "session.json at %s is unreadable (%s); overwriting on save.",
                session_path,
                exc,
            )
            session_data = {}
        scene_order = [s.id for s in self._scenes]
        if scene_order != self._saved_scene_order or "scenes_order" not in session_data:
            session_data["scenes_order"] = scene_order
        session_data.setdefault("ui_state", {})["last_run_id"] = self._last_run_id
        tmp_s = session_path.with_suffix(".json.tmp")
        tmp_s.write_text(json.dumps(session_data, indent=2))
        os.replace(tmp_s, session_path)
        self._saved_scene_order = scene_order

    def save_annotation(self) -> Path:
        """Write the annotation if it changed or has no file yet; return its path."""
        path = self._dir / "annotations" / "default.json"
        digest = _digest(self._annotation)
        if digest != self._annotation_digest or not path.exists():
            save_annotation(path, self._annotation)
            self._annotation_digest = digest
        return path

    def save_as(self, path: str | Path) -> None:
        """Write ``project.yaml`` and the annotation to ``path``.

        Runs, scenes and session state are not copied.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self._project.to_yaml(path / "project.yaml")
        (path / "annotations").mkdir(exist_ok=True)
        save_annotation(path / "annotations" / "default.json", self._annotation)

    def close(self) -> None:
        """End the session without saving; no file stays open between calls."""

    def _require_writable(self) -> None:
        if self._read_only:
            raise RuntimeError(f"Project is open read-only: {self._dir}")

    def record_run(self, run_id: str, manifest: dict) -> None:
        """Write the run manifest (JSON content), mark it latest and save.

        Keys in ``manifest`` override ``run_id`` and ``config_fingerprint``.
        """
        self._require_writable()
        run_dir = self._dir / "runs" / validate_run_id(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "run_id": run_id,
            "config_fingerprint": self.config_fingerprint(),
            **manifest,
        }
        (run_dir / "manifest.yaml").write_text(json.dumps(payload, indent=2))
        self._last_run_id = run_id
        # Command-line runs close the store right away; persist the latest-run
        # pointer so that reopening the project restores this result.
        self.save()

    def list_runs(self) -> list[dict]:
        """Return the run manifests; ``run_id`` defaults to the folder name."""
        runs_dir = self._dir / "runs"
        result: list[dict] = []
        if not runs_dir.exists():
            return result
        for run_dir in sorted(runs_dir.iterdir()):
            manifest = run_dir / "manifest.yaml"
            if manifest.exists():
                result.append({"run_id": run_dir.name, **json.loads(manifest.read_text())})
        return result

    def has_results(self, run_id: str) -> bool:
        return (self._dir / "runs" / run_id / "results.h5").is_file()

    def latest_run_id(self) -> str | None:
        """Return the most recent run that has results, or None."""
        run_ids = [run["run_id"] for run in self.list_runs() if self.has_results(run["run_id"])]
        if self._last_run_id in run_ids:
            return self._last_run_id
        runs_dir = self._dir / "runs"
        return max(
            run_ids,
            key=lambda run_id: (runs_dir / run_id / "results.h5").stat().st_mtime_ns,
            default=None,
        )

    def delete_runs(self, run_ids: list[str] | tuple[str, ...]) -> list[str]:
        """Permanently delete result runs, repair ``last_run_id`` and save.

        Only runs reported by :meth:`list_runs` are deleted, so other folders
        under ``runs/`` are left alone. Raises ``ValueError`` for IDs that are
        not plain names. Returns the IDs actually deleted.
        """
        self._require_writable()
        requested = list(dict.fromkeys(validate_run_id(str(run_id)) for run_id in run_ids))

        managed = {run["run_id"] for run in self.list_runs()}
        deleted: list[str] = []
        for run_id in requested:
            if run_id not in managed:
                continue
            run_dir = self._dir / "runs" / run_id
            if run_dir.is_dir():
                shutil.rmtree(run_dir)
                deleted.append(run_id)

        if not deleted:
            return []

        remaining = self.list_runs()
        if self._last_run_id in deleted:
            self._last_run_id = remaining[-1]["run_id"] if remaining else None
        self.save()
        return deleted

    def config_fingerprint(self) -> str:
        return compute_fingerprint(self._project, self._annotation, self._dir)

    def is_stale(self, run_id: str) -> bool:
        """Return True if the run is unknown or its config fingerprint differs."""
        runs = {r["run_id"]: r for r in self.list_runs()}
        if run_id not in runs:
            return True
        return runs[run_id].get("config_fingerprint") != self.config_fingerprint()

    @property
    def project(self) -> ProjectModel:
        return self._project

    @property
    def annotation(self) -> AnnotationSchema:
        return self._annotation

    @property
    def last_run_id(self) -> str | None:
        return self._last_run_id

    @last_run_id.setter
    def last_run_id(self, value: str | None) -> None:
        self._last_run_id = value

    @property
    def scenes(self) -> list:
        return list(self._scenes)

    def add_scene(self, spec) -> None:
        self._scenes = [*self._scenes, spec]
        self._scenes_dirty.add(spec.id)

    def update_scene(self, spec) -> None:
        self._scenes = [spec if s.id == spec.id else s for s in self._scenes]
        self._scenes_dirty.add(spec.id)

    def remove_scene(self, scene_id: str) -> None:
        self._scenes = [s for s in self._scenes if s.id != scene_id]
        self._scenes_dirty.discard(scene_id)
        _delete_scene(scene_id, self._dir / "scenes")
