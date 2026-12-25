"""Profile composite figure: calibration, sampling, measurement and rendering.

The names exported here are the public API of this subpackage.
"""

from openfcd.core.profile.calibration import (
    ProfileVizParams,
    SpatialCalibration,
    format_profile_x_range,
    parse_profile_x_range,
    resolve_spatial_calibration,
)
from openfcd.core.profile.measure import (
    BodySource,
    resolve_body_polygon,
)
from openfcd.core.profile.render import (
    PROFILE_COMPOSITE_DEFAULTS,
    ProfileCompositeContext,
    build_profile_composite_context,
    render_profile_composite_context,
)
from openfcd.core.profile.window import (
    ProfileLineLike,
    ProfileWindow,
    extract_profile_window,
)

__all__ = [
    "BodySource",
    "PROFILE_COMPOSITE_DEFAULTS",
    "ProfileCompositeContext",
    "ProfileLineLike",
    "ProfileVizParams",
    "ProfileWindow",
    "SpatialCalibration",
    "build_profile_composite_context",
    "extract_profile_window",
    "format_profile_x_range",
    "parse_profile_x_range",
    "render_profile_composite_context",
    "resolve_body_polygon",
    "resolve_spatial_calibration",
]
