"""Orientation, x range and colormap of the profile composite figure."""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from openfcd.core.profile import (
    ProfileVizParams,
    build_profile_composite_context,
    extract_profile_window,
    render_profile_composite_context,
)
from openfcd.core.profile.measure import _largest_nan_span, _nan_body_bbox


@pytest.mark.parametrize(
    "line, expected_right_up",
    [
        (((150.0, 100.0), (150.0, 200.0)), (15.0, 20.0)),
        (((100.0, 150.0), (200.0, 150.0)), (-20.0, 15.0)),
        (((150.0, 200.0), (150.0, 100.0)), (-15.0, -20.0)),
        (((200.0, 150.0), (100.0, 150.0)), (20.0, -15.0)),
    ],
    ids=["to the right", "downwards", "to the left", "upwards"],
)
def test_heatmap_is_a_rotated_and_not_mirrored_camera_image(line, expected_right_up):
    rows, cols = np.mgrid[:301, :301]
    # A spot 15 px to the right of the line center and 20 px above it.
    eta = (np.hypot(rows - 130, cols - 165) < 4).astype(float)
    context = build_profile_composite_context(
        eta=eta,
        profile_line=line,
        viz_params={
            "px_per_mm": 1.0,
            "y_range_mm": 80.0,
            "min_roi_width_mm": 110.0,
            "min_roi_height_mm": 80.0,
            "cmap": "gray",
            "vmin": 0.0,
            "vmax": 1.0,
        },
        spatial_calibration={"pixel_per_mm": 1.0},
    )
    fig = Figure(figsize=(7.0, 7.0), dpi=100)
    canvas = FigureCanvasAgg(fig)
    render_profile_composite_context(context, fig=fig)
    canvas.draw()

    ax = fig.axes[0]
    box = ax.get_window_extent()
    pixels = np.asarray(canvas.buffer_rgba())[::-1, :, :3]
    inside = pixels[int(box.y0) + 3 : int(box.y1) - 3, int(box.x0) + 3 : int(box.x1) - 3]
    up, right = np.nonzero(inside.min(axis=2) > 200)
    px_per_mm = box.width / np.ptp(ax.get_xlim())
    center_up, center_right = inside.shape[0] / 2, inside.shape[1] / 2

    assert (right.mean() - center_right) / px_per_mm == pytest.approx(expected_right_up[0], abs=1.0)
    assert (up.mean() - center_up) / px_per_mm == pytest.approx(expected_right_up[1], abs=1.0)


def _render_with_x_range(x_range_mm, row=40.0):
    context = build_profile_composite_context(
        eta=np.ones((80, 601)),
        profile_line=((row, 250.0), (row, 350.0)),
        viz_params={"x_range_mm": x_range_mm, "y_range_mm": 20.0},
        spatial_calibration={"pixel_per_mm": 1.0},
    )
    return render_profile_composite_context(context)


def test_off_center_x_range_is_covered():
    window = extract_profile_window(
        np.ones((80, 601)), ((40.0, 250.0), (40.0, 350.0)), x_range_mm=(100.0, 200.0)
    )
    assert window.x_mm[0] <= -80.0
    assert window.x_mm[-1] >= 200.0

    fig = _render_with_x_range((100.0, 200.0))
    assert fig.axes[0].get_xlim() == pytest.approx((100.0, 200.0))


@pytest.mark.parametrize("row", [40.0, 5.0], ids=["mid-image", "near the top edge"])
def test_x_range_outside_the_image_is_reported(row):
    fig = _render_with_x_range((400.0, 500.0), row)

    assert len(fig.axes) == 1
    assert fig.axes[0].texts[0].get_text() == "No data in the x range 400:500 mm"


def test_unknown_colormap_falls_back_to_the_default():
    assert ProfileVizParams.from_mapping({"cmap": "no-such-map"}).cmap == "RdBu_r"
    assert ProfileVizParams.from_mapping({"cmap": "viridis"}).cmap == "viridis"


def test_only_gaps_inside_the_image_count_as_body():
    eta = np.ones((40, 87))
    line = ((20.0, 0.0), (20.0, 86.0))
    # The 160 x 50 mm window reaches beyond the 87 x 40 mm image.
    size = {"min_roi_width_mm": 160.0, "min_roi_height_mm": 50.0}
    window = extract_profile_window(eta, line, **size)
    assert np.isnan(window.eta).any()
    assert _nan_body_bbox(window) is None
    assert _largest_nan_span(window.x_mm, window.eta[len(window.y_mm) // 2]) is None

    eta[12:29, 30:51] = np.nan
    window = extract_profile_window(eta, line, **size)
    assert _nan_body_bbox(window) == pytest.approx((-13.0, 7.0, -8.0, 8.0), abs=1.0)
    span = _largest_nan_span(window.x_mm, window.eta[len(window.y_mm) // 2])
    assert span == pytest.approx((-13.0, 7.0), abs=1.0)
