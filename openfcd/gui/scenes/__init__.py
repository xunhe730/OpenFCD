"""Scene views, exported lazily.

Keep this initializer free of eager imports: it runs during main-window startup,
and importing the matplotlib-backed ``EtaMap`` builds the font cache before any
result scene is selected.
"""

from __future__ import annotations

__all__ = ["EtaMap"]


def __getattr__(name: str):
    if name == "EtaMap":
        from openfcd.gui.scenes.eta_map import EtaMap

        return EtaMap
    raise AttributeError(name)
