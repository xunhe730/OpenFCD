"""``ProfileVizParams.from_mapping`` — fallback-on-invalid-input regression."""

from __future__ import annotations

from openfcd.core.profile.calibration import ProfileVizParams


def test_from_mapping_missing_keys_uses_defaults():
    viz = ProfileVizParams.from_mapping({})
    assert viz.dpi == 150.0
    assert viz.figure_width == 8.6
    assert viz.figure_height == 5.8
    assert viz.colorbar == "bottom"
    assert viz.cmap == "RdBu_r"
    assert viz.vmin is None
    assert viz.vmax is None
    assert viz.title is None


def test_from_mapping_none_payload_uses_defaults():
    viz = ProfileVizParams.from_mapping(None)
    assert viz == ProfileVizParams()


def test_from_mapping_type_error_falls_back_to_defaults():
    # Strings that aren't numbers must not crash the renderer.
    viz = ProfileVizParams.from_mapping(
        {"dpi": "junk", "figure_width": "x", "vmin": "abc", "vmax": "nope"}
    )
    assert viz.dpi == 150.0
    assert viz.figure_width == 8.6
    assert viz.vmin is None
    assert viz.vmax is None


def test_from_mapping_out_of_range_uses_defaults():
    # Non-positive sizes/dpi are nonsense → fall back to defaults.
    viz = ProfileVizParams.from_mapping({"dpi": -10, "figure_width": 0, "figure_height": -1.5})
    assert viz.dpi == 150.0
    assert viz.figure_width == 8.6
    assert viz.figure_height == 5.8


def test_from_mapping_legacy_colorbar_right_aliases_to_bottom():
    assert ProfileVizParams.from_mapping({"colorbar": "right"}).colorbar == "bottom"
    assert ProfileVizParams.from_mapping({"colorbar": "Garbage"}).colorbar == "bottom"
    assert ProfileVizParams.from_mapping({"colorbar": "none"}).colorbar == "none"


def test_from_mapping_accepts_string_numerics():
    viz = ProfileVizParams.from_mapping({"dpi": "200", "vmin": "-1.5", "vmax": "1.5"})
    assert viz.dpi == 200.0
    assert viz.vmin == -1.5
    assert viz.vmax == 1.5


def test_from_mapping_preserves_title_text():
    viz = ProfileVizParams.from_mapping({"title": "frame 42"})
    assert viz.title == "frame 42"
