"""Embedded reference previews must not enter the dynamic frame index."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openfcd.core.reference_candidates import ensure_legacy_candidate
from openfcd.gui.mainwindow import MainWindow, _project_reference_images
from openfcd.gui.panels.sim_tree import ROLE_DATA, ROLE_NODE_TYPE, NodeType, SimTree
from openfcd.io.store import FileSessionStore
from openfcd.pipeline.inputs import find_reference_file, resolve_reference


def _images_parent(tree: SimTree):
    root = tree.topLevelItem(0)
    return next(
        root.child(index)
        for index in range(root.childCount())
        if root.child(index).data(0, ROLE_NODE_TYPE) == NodeType.IMAGES
    )


def test_project_reference_images_discovers_built_and_sample(tmp_path: Path) -> None:
    (tmp_path / "reference_built.jpg").write_bytes(b"built")
    (tmp_path / "reference_sample.png").write_bytes(b"sample")
    (tmp_path / "reference_manifest.json").write_text(
        json.dumps({"reference_sample_png": {"source_frame": "frame_000123.png"}}),
        encoding="utf-8",
    )
    project = SimpleNamespace(reference=SimpleNamespace(source="reference_built.jpg"))

    refs = _project_reference_images(tmp_path, project)

    assert [item["kind"] for item in refs] == ["synthesized", "sample"]
    assert [Path(item["path"]).name for item in refs] == [
        "reference_built.jpg",
        "reference_sample.png",
    ]
    assert [item["is_current"] for item in refs] == [True, False]
    assert "external mean" in refs[0]["label"]
    assert "external single sample" in refs[1]["label"]
    assert "frame_000123.png" in refs[1]["label"]


def test_reference_built_from_the_project_frames_is_not_called_external(tmp_path: Path) -> None:
    (tmp_path / "reference_built.jpg").write_bytes(b"built")
    reference = SimpleNamespace(
        source="reference_built.jpg", mode="build", build_params={"n": 5, "reducer": "mean"}
    )

    refs = _project_reference_images(tmp_path, SimpleNamespace(reference=reference))

    assert [item["label"] for item in refs] == ["Reference · mean of 5 frames"]


def test_project_reference_images_labels_rebuilt_candidate_and_review(tmp_path: Path) -> None:
    (tmp_path / "reference_built.jpg").write_bytes(b"built")
    preview = tmp_path / "references" / "rebuilt" / "preview.png"
    preview.parent.mkdir(parents=True)
    preview.write_bytes(b"preview")
    project = SimpleNamespace(
        reference=SimpleNamespace(
            mode="build",
            source="reference_built.jpg",
            active_id="",
            build_params={"source_reference_id": "15-1-ref", "n": 262},
            candidates=[
                {
                    "id": "rebuilt",
                    "kind": "masked_mean_reconstructed",
                    "artifacts": {"preview": "references/rebuilt/preview.png"},
                    "graph": {"nodes": [{"kind": "sources", "count": 4105}]},
                    "compatibility": {"status": "unverified"},
                }
            ],
        )
    )

    refs = _project_reference_images(tmp_path, project)

    candidate = refs[-1]
    assert "full-sequence masked reconstruction" in candidate["label"]
    assert "rebuilt" in candidate["label"]
    assert "4105 frames" in candidate["label"]
    assert "review: pending" in candidate["label"]
    assert "Compatibility: unverified" in candidate["tooltip"]


def test_reference_nodes_do_not_shift_or_select_dynamic_indices(qapp) -> None:
    tree = SimTree()
    frames = [Path(f"/tmp/frame_{index:06d}.png") for index in range(3)]
    references = [
        {
            "path": "/tmp/reference_built.jpg",
            "kind": "synthesized",
            "label": "reference_built.jpg",
            "is_current": True,
        },
        {
            "path": "/tmp/reference_sample.png",
            "kind": "sample",
            "label": "reference_sample.png",
            "is_current": False,
        },
    ]

    tree.populate_from_session(
        "project",
        frames,
        ref_index=-1,
        reference_images=references,
    )

    parent = _images_parent(tree)
    assert parent.text(0) == "Images (3 + 2 imported)"
    assert parent.childCount() == 5
    assert [parent.child(i).data(0, ROLE_NODE_TYPE) for i in range(2)] == [
        NodeType.REFERENCE_IMAGE,
        NodeType.REFERENCE_IMAGE,
    ]
    assert [parent.child(i).data(0, ROLE_DATA) for i in range(2, 5)] == [0, 1, 2]

    parent.child(0).setSelected(True)
    parent.child(3).setSelected(True)
    assert tree.selected_frame_indices() == [1]
    assert parent.child(0).text(0).endswith("[ACTIVE]")
    assert not parent.child(1).text(0).endswith("[ACTIVE]")

    tree.update_reference_path_mark("/tmp/reference_sample.png")
    assert not parent.child(0).text(0).endswith("[ACTIVE]")
    assert parent.child(1).text(0).endswith("[ACTIVE]")
    assert [parent.child(i).data(0, ROLE_DATA) for i in range(2, 5)] == [0, 1, 2]


def test_images_reference_actions_are_visible_and_emit(qapp) -> None:
    from PyQt6.QtWidgets import QMenu

    tree = SimTree()
    called: list[str] = []
    tree.build_full_sequence_reference_requested.connect(lambda: called.append("build"))
    tree.import_single_reference_requested.connect(lambda: called.append("import"))
    tree.assess_active_reference_requested.connect(lambda: called.append("assess"))
    menu = QMenu(tree)

    tree._add_reference_library_actions(menu)

    actions = menu.actions()
    assert [action.text() for action in actions] == [
        "Build Full-sequence Candidate",
        "Import Single Image…",
        "Assess Active Reference",
    ]
    for action in actions:
        action.trigger()
    assert called == ["build", "import", "assess"]


def test_imported_candidate_can_be_set_as_reference(qapp, tmp_path: Path) -> None:
    project_dir = tmp_path / "candidate.ofcd"
    store = FileSessionStore.new(project_dir, "candidate")
    store.project.reference.mode = "build"
    store.project.reference.source = "reference_built.jpg"
    (project_dir / "reference_built.jpg").write_bytes(b"built")
    sample = project_dir / "reference_sample.png"
    sample.write_bytes(b"sample")
    store.save()
    store.close()

    window = MainWindow()
    window._session.open_project(project_dir)
    window._on_set_reference_path(str(sample))

    assert window._session.project.reference.mode == "use_existing"
    assert window._session.project.reference.source == "reference_sample.png"
    assert len(window._frames) == 0


def test_only_the_activated_candidate_is_marked(qapp) -> None:
    tree = SimTree()
    paths = [f"/tmp/references/{name}/preview.png" for name in ("a", "b")]
    references = [
        {"path": path, "kind": "single", "label": path, "is_current": False} for path in paths
    ]
    tree.populate_from_session("project", [], ref_index=-1, reference_images=references)
    tree.update_reference_path_mark(paths[1])
    parent = _images_parent(tree)
    active = [parent.child(i).text(0).endswith("[ACTIVE]") for i in range(2)]
    assert active == [False, True]


def test_reference_file_of_a_legacy_candidate_is_the_one_loaded(tmp_path: Path) -> None:
    project = FileSessionStore.new(tmp_path / "legacy.ofcd", "legacy").project
    np.save(tmp_path / "old.npy", np.zeros((4, 4)))
    np.save(tmp_path / "new.npy", np.ones((4, 4)))
    project.reference.mode = "use_existing"
    project.reference.source = "old.npy"
    ensure_legacy_candidate(project, tmp_path)
    project.reference.source = "new.npy"

    assert find_reference_file(project, tmp_path) == tmp_path / "new.npy"
    assert resolve_reference(project, tmp_path).max() == 1.0
