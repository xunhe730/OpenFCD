"""Self-check: every FIGURE_IDS entry has a registered renderer.

The :mod:`openfcd.core.figures` module declares the canonical ``FIGURE_IDS``
set and an initially-empty ``RENDERERS`` dict.  Concrete renderers are
registered in :mod:`openfcd.gui.renderers` (see its ``__init__``).  This
test asserts that the import side-effect actually fills in every id.

If this test ever fails, either a new figure id was added to ``FIGURE_IDS``
without a matching ``RENDERERS[...] = ...`` line, or a renderer was removed
without updating ``FIGURE_IDS``.
"""

from __future__ import annotations


def test_all_figure_ids_have_renderer() -> None:
    import openfcd.gui.renderers  # noqa: F401 — import for registration side effects
    from openfcd.core.figures import FIGURE_IDS, RENDERERS

    missing = FIGURE_IDS - RENDERERS.keys()
    assert not missing, f"FIGURE_IDS without registered renderer: {sorted(missing)}"


def test_no_renderers_outside_figure_ids() -> None:
    """Catches the reverse mismatch: a registered renderer not declared."""
    import openfcd.gui.renderers  # noqa: F401
    from openfcd.core.figures import FIGURE_IDS, RENDERERS

    extras = set(RENDERERS.keys()) - FIGURE_IDS
    assert not extras, f"RENDERERS keys not in FIGURE_IDS: {sorted(extras)}"
