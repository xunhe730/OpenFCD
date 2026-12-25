from __future__ import annotations

from types import SimpleNamespace


def test_opening_project_selects_first_result_scene(qapp) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.io.scene import SceneSpec, SceneType

    class _Tree:
        def __init__(self) -> None:
            self.selected = None
            self.blocked: list[bool] = []

        def find_scene_item(self, scene_id: str):
            return {"id": scene_id}

        def blockSignals(self, value: bool) -> bool:
            self.blocked.append(bool(value))
            return False

        def setCurrentItem(self, item) -> None:
            self.selected = item

    class _SceneCoord:
        def __init__(self) -> None:
            self.keys: list[str] = []

        def on_node_selected(self, key: str) -> None:
            self.keys.append(key)

    class _Status:
        def __init__(self) -> None:
            self.items = None

        def set_items(self, items) -> None:
            self.items = items

    w = MainWindow.__new__(MainWindow)
    w._current_scene_id = None
    w._sim_tree = _Tree()
    w._scene_coord = _SceneCoord()
    w._status_bar = _Status()
    w._session = SimpleNamespace(
        scenes=[
            SceneSpec(
                id="sample-eta-run-1",
                name="η Samples — run-1",
                type=SceneType.ETA_MAP,
                frame_indices=[0],
                run_id="run-1",
            ),
            SceneSpec(
                id="rms",
                name="RMS — latest run",
                type=SceneType.RMS,
                frame_indices=[0],
                run_id="run-1",
            ),
            SceneSpec(
                id="eta",
                name="η Map — latest run",
                type=SceneType.ETA_MAP,
                frame_indices=[0],
                run_id="run-1",
            ),
        ],
    )

    w._select_initial_result_scene("run-1")

    assert w._sim_tree.selected == {"id": "sample-eta-run-1"}
    assert w._scene_coord.keys == ["scene_item"]
    assert w._status_bar.items == ["Ready", "Showing results: η Samples — run-1"]
    assert w._sim_tree.blocked == [True, False]


def test_opening_project_falls_back_to_eta_when_sample_scene_absent(qapp) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.io.scene import SceneSpec, SceneType

    class _Tree:
        def __init__(self) -> None:
            self.selected = None

        def find_scene_item(self, scene_id: str):
            return {"id": scene_id}

        def blockSignals(self, _value: bool) -> bool:
            return False

        def setCurrentItem(self, item) -> None:
            self.selected = item

    class _SceneCoord:
        def on_node_selected(self, _key: str) -> None:
            pass

    class _Status:
        def set_items(self, _items) -> None:
            pass

    w = MainWindow.__new__(MainWindow)
    w._current_scene_id = None
    w._sim_tree = _Tree()
    w._scene_coord = _SceneCoord()
    w._status_bar = _Status()
    w._session = SimpleNamespace(
        scenes=[
            SceneSpec(
                id="rms",
                name="RMS — latest run",
                type=SceneType.RMS,
                frame_indices=[0],
                run_id="run-1",
            ),
            SceneSpec(
                id="eta",
                name="η Map — latest run",
                type=SceneType.ETA_MAP,
                frame_indices=[0],
                run_id="run-1",
            ),
        ],
    )

    w._select_initial_result_scene("run-1")

    assert w._sim_tree.selected == {"id": "eta"}


def test_opening_project_does_not_override_existing_scene(qapp) -> None:
    from openfcd.gui.mainwindow import MainWindow
    from openfcd.io.scene import SceneSpec, SceneType

    class _Tree:
        def find_scene_item(self, scene_id: str):  # pragma: no cover - should not run
            raise AssertionError("existing scene selection should be preserved")

    class _SceneCoord:
        def on_node_selected(self, key: str) -> None:  # pragma: no cover - should not run
            raise AssertionError("existing scene selection should be preserved")

    w = MainWindow.__new__(MainWindow)
    w._current_scene_id = "manual-scene"
    w._sim_tree = _Tree()
    w._scene_coord = _SceneCoord()
    w._session = SimpleNamespace(
        scenes=[
            SceneSpec(
                id="eta",
                name="η Map",
                type=SceneType.ETA_MAP,
                frame_indices=[0],
                run_id="run-1",
            )
        ],
    )

    w._select_initial_result_scene("run-1")
