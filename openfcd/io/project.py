"""Schema of the ``project.yaml`` file of a project."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError


def _load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load project YAML as a plain mapping.

    Round-trip loading is very slow for projects whose reference manifests list
    thousands of frame hashes, and comments are not needed here. PyYAML is used
    when installed, with its C loader if available, otherwise ruamel's safe
    loader.
    """
    try:
        import yaml as pyyaml  # type: ignore[import-not-found]
    except Exception:
        yaml = YAML(typ="safe", pure=False)
        load, syntax_error = yaml.load, YAMLError
    else:
        loader = getattr(pyyaml, "CSafeLoader", pyyaml.SafeLoader)
        load, syntax_error = partial(pyyaml.load, Loader=loader), pyyaml.YAMLError
    with open(path, encoding="utf-8") as f:
        try:
            data = load(f)
        except syntax_error as exc:
            raise ValueError(f"Invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise TypeError(f"Project YAML must contain a mapping, got {type(data).__name__}")
    return dict(data)


class OpticalLayer(BaseModel):
    thickness_mm: float
    medium: str
    n: float


class OpticalStack(BaseModel):
    preset: Literal["pattern_below_window", "immersed_pattern", "custom"]
    layers: list[OpticalLayer] = []


class GeometryConfig(BaseModel):
    # Despite the name (kept for stored projects), this is the side of one
    # checkerboard cell, not a full black-white period.
    pattern_period_mm: float
    optical_stack: OpticalStack

    @property
    def checker_cell_mm(self) -> float:
        return self.pattern_period_mm


class DataConfig(BaseModel):
    frames_dir: str
    pattern: str = "Img*.jpg"
    time_step_ms: float | None = None
    disabled_frame_indices: list[int] = []


class ReferenceConfig(BaseModel):
    mode: Literal["build", "use_existing", "first_frame"] = "build"
    source: str = ""
    build_params: dict = Field(
        default_factory=lambda: {"n": 100, "stride": 11, "reducer": "median"}
    )
    # Candidate artifacts live in the project and are immutable once written.
    # ``mode``/``source`` stay populated for readers that ignore ``active_id``.
    active_id: str = ""
    candidates: list[dict] = Field(default_factory=list)


class BatchConfig(BaseModel):
    range: str
    annotation: str = ""
    forward_direction: list[float] | None = None


class MaskConfig(BaseModel):
    mode: Literal["manual", "auto", "tracked"] = "manual"
    dilate_cells: float = 3.0
    cell_mm: float = 1.2
    # Shape fitted to tracked masks. "box" preserves the geometry of box anchors
    # through propagation.
    auto_fit_mode: Literal["edge", "box"] = "edge"
    auto_box_method: Literal["min_area_rect", "axis_aligned"] = "min_area_rect"
    fallback: dict = Field(default_factory=lambda: {"mode": "manual"})


class TaperConfig(BaseModel):
    kind: Literal["tukey", "hann", "none"] = "tukey"
    alpha: float = 0.08


class ProcessConfig(BaseModel):
    flatfield_sigma: float = 300.0
    flatfield_sigma_auto: bool = True
    auto_scale_ref: bool = True
    detrend: Literal["plane", "none"] = "plane"
    taper: TaperConfig = Field(default_factory=TaperConfig)
    edge_nan_mm: float = 3.0
    # Standard deviation in px of the Gaussian whose smoothed field is subtracted
    # from eta, to suppress drift from illumination or pattern-position mismatch
    # between reference and frame. Waves lose about half their amplitude at a
    # wavelength of 5.3 times this value, and more beyond. 0 disables the step.
    highpass_sigma_px: float = 0.0
    # Fill small enclosed NaN holes in eta, typically masked glints. 0 disables.
    small_hole_fill_radius_mm: float = 1.0


class QCConfig(BaseModel):
    saturated_ratio_warning: float = 0.001
    invalid_ratio_warning: float = 0.20
    carrier_amp_median_min_warning: float = 1e-6
    poisson_norm_warning: float = 0.10
    poisson_norm_fail: float = 0.20
    curl_norm_warning: float = 0.10
    curl_norm_fail: float = 0.20
    max_abs_phase_warning: float = 0.7 * 3.141592653589793
    max_abs_phase_fail: float = 0.9 * 3.141592653589793


class ProfileConfig(BaseModel):
    px_per_mm: float = 7.27
    skip_mm: float = 5.0
    strip_mm: float = 2.0


class ROIConfig(BaseModel):
    x_mm: float = 140.0
    y_mm: float = 0.0
    auto_scale: bool = True


class RunConfig(BaseModel):
    workers: int | None = None
    chunksize: int = 16
    skip_existing: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    hdf5_compression: Literal["none", "gzip"] = "gzip"
    hdf5_compression_level: int = Field(default=1, ge=0, le=9)
    # On-disk dtype of eta, summaries and floating-point QC maps; it does not
    # affect the precision of the computation.
    hdf5_storage_dtype: Literal["float64", "float32"] = "float32"
    # Together, the QC maps of a frame are several times larger than eta.
    # "sampled" keeps them for evenly spaced frames only; scalar QC results are
    # stored for every computed frame either way.
    qc_map_policy: Literal["all", "sampled"] = "all"
    qc_map_samples: int = Field(default=24, ge=1)


class CompositeConfig(BaseModel):
    enabled: bool = False
    layout: Literal["1x2", "2x1", "2x2", "free"] = "2x1"
    members: list[str] = Field(default_factory=lambda: ["eta_heatmap", "wavelength_profile"])


class FiguresConfig(BaseModel):
    eta_heatmap: bool = True
    wavelength_profile: bool = True
    rms_map: bool = True
    sample_grid: bool = True
    eta_timeseries: bool = False
    composite: CompositeConfig = Field(default_factory=CompositeConfig)


class OutputConfig(BaseModel):
    dir: str = ""
    result_file: str = "results.h5"
    figures: FiguresConfig = Field(default_factory=FiguresConfig)


class VizConfig(BaseModel):
    eta_vmin_mm: float | None = None
    eta_vmax_mm: float | None = None
    cmap: str = "RdBu_r"
    figure_dpi: int = 200


class ProjectModel(BaseModel):
    format_version: int = 0
    name: str
    created: str
    geometry: GeometryConfig
    data: DataConfig
    reference: ReferenceConfig = Field(default_factory=ReferenceConfig)
    batches: list[BatchConfig] = Field(default_factory=list)
    mask: MaskConfig = Field(default_factory=MaskConfig)
    process: ProcessConfig = Field(default_factory=ProcessConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    profile: ProfileConfig = Field(default_factory=ProfileConfig)
    roi: ROIConfig = Field(default_factory=ROIConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    viz: VizConfig = Field(default_factory=VizConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ProjectModel:
        return cls.model_validate(_load_yaml_mapping(path))

    @classmethod
    def from_dict(cls, d: dict) -> ProjectModel:
        return cls.model_validate(d)

    def to_yaml(self, path: str | Path | None = None) -> str:
        import io

        yaml = YAML()
        yaml.default_flow_style = False
        data = self.model_dump()
        buf = io.StringIO()
        yaml.dump(data, buf)
        result = buf.getvalue()
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(result)
        return result
