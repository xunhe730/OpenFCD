"""Frame quality verdicts, noise statistics and QC figures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from openfcd.io.result import HDF5ResultStore


@dataclass(frozen=True)
class QCThresholds:
    """Warning and failure limits for frame-level QC statistics; phases are in rad."""

    saturated_ratio_warn: float = 0.001
    invalid_ratio_warn: float = 0.20
    carrier_amp_median_min_warn: float = 1e-6
    poisson_norm_warn: float = 0.10
    poisson_norm_fail: float = 0.20
    curl_norm_warn: float = 0.10
    curl_norm_fail: float = 0.20
    max_abs_phase_warn: float = 0.7 * np.pi
    max_abs_phase_fail: float = 0.9 * np.pi


def thresholds_from_config(config: Any | None) -> QCThresholds:
    """Build thresholds from a QC config object or mapping, using defaults for gaps."""
    defaults = QCThresholds()
    if config is None:
        return defaults
    data = config.model_dump() if hasattr(config, "model_dump") else dict(config)
    return QCThresholds(
        saturated_ratio_warn=float(
            data.get("saturated_ratio_warning", defaults.saturated_ratio_warn)
        ),
        invalid_ratio_warn=float(data.get("invalid_ratio_warning", defaults.invalid_ratio_warn)),
        carrier_amp_median_min_warn=float(
            data.get("carrier_amp_median_min_warning", defaults.carrier_amp_median_min_warn)
        ),
        poisson_norm_warn=float(data.get("poisson_norm_warning", defaults.poisson_norm_warn)),
        poisson_norm_fail=float(data.get("poisson_norm_fail", defaults.poisson_norm_fail)),
        curl_norm_warn=float(data.get("curl_norm_warning", defaults.curl_norm_warn)),
        curl_norm_fail=float(data.get("curl_norm_fail", defaults.curl_norm_fail)),
        max_abs_phase_warn=float(data.get("max_abs_phase_warning", defaults.max_abs_phase_warn)),
        max_abs_phase_fail=float(data.get("max_abs_phase_fail", defaults.max_abs_phase_fail)),
    )


def qc_verdict(stats: dict[str, Any], thresholds: QCThresholds | None = None) -> dict[str, Any]:
    """Return the PASS/WARN/FAIL verdict and reasons for frame-level QC statistics.

    Also add the normalized residual entries to ``stats``.
    """
    t = thresholds or QCThresholds()
    severity = "PASS"
    reasons: list[str] = []

    def value(name: str) -> float | None:
        raw = stats.get(name)
        if raw is None:
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        return val if np.isfinite(val) else None

    def warn_if(name: str, limit: float, label: str) -> None:
        nonlocal severity
        val = value(name)
        if val is not None and val > limit:
            severity = "WARN" if severity == "PASS" else severity
            reasons.append(f"{label} {val:.4g} > warn {limit:.4g}")

    def fail_warn_norm(name: str, warn: float, fail: float, label: str) -> None:
        nonlocal severity
        val = value(name)
        if val is None:
            return
        if val > fail:
            severity = "FAIL"
            reasons.append(f"{label} {val:.4g} > fail {fail:.4g}")
        elif val > warn:
            severity = "WARN" if severity == "PASS" else severity
            reasons.append(f"{label} {val:.4g} > warn {warn:.4g}")

    warn_if("saturated_ratio", t.saturated_ratio_warn, "saturated_ratio")
    warn_if("invalid_ratio", t.invalid_ratio_warn, "invalid_ratio")
    carrier_amp = value("carrier_amp_median")
    if carrier_amp is not None and carrier_amp <= t.carrier_amp_median_min_warn:
        severity = "WARN" if severity == "PASS" else severity
        reasons.append(
            f"carrier_amp_median {carrier_amp:.4g} <= warn {t.carrier_amp_median_min_warn:.4g}"
        )

    slope_rms = value("slope_rms")
    poisson = value("poisson_residual_rms")
    curl = value("curl_inconsistency_rms")
    if slope_rms is not None and slope_rms > 1e-12:
        if poisson is not None:
            stats["poisson_residual_norm"] = poisson / slope_rms
        if curl is not None:
            px_per_mm = value("pixel_per_mm")
            if px_per_mm is not None and px_per_mm > 0:
                # curl is in 1/mm and slope_rms is dimensionless. Scaling by
                # the pixel pitch gives a dimensionless ratio.
                stats["curl_inconsistency_norm"] = curl / (slope_rms * px_per_mm)
                stats["curl_inconsistency_norm_basis"] = "per_pixel"
            else:
                # Without a calibration, keep the unscaled ratio (in 1/mm)
                # rather than assume a length scale.
                stats["curl_inconsistency_norm"] = curl / slope_rms
                stats["curl_inconsistency_norm_basis"] = "legacy_per_mm"
    else:
        if poisson is not None:
            stats["poisson_residual_norm"] = poisson
        if curl is not None:
            stats["curl_inconsistency_norm"] = curl
            stats["curl_inconsistency_norm_basis"] = "absolute"

    fail_warn_norm(
        "poisson_residual_norm", t.poisson_norm_warn, t.poisson_norm_fail, "poisson_residual_norm"
    )
    fail_warn_norm(
        "curl_inconsistency_norm", t.curl_norm_warn, t.curl_norm_fail, "curl_inconsistency_norm"
    )
    fail_warn_norm("max_abs_phase", t.max_abs_phase_warn, t.max_abs_phase_fail, "max_abs_phase")

    phase_residual_rms = value("phase_residual_rms")
    if phase_residual_rms is not None and phase_residual_rms > t.max_abs_phase_warn:
        severity = "WARN" if severity == "PASS" else severity
        reasons.append(
            f"phase_residual_rms {phase_residual_rms:.4g} > warn {t.max_abs_phase_warn:.4g}"
        )

    return {"verdict": severity, "reasons": reasons}


def _sample_frame_ids(frame_ids: list[int], max_frames: int) -> set[int]:
    if max_frames <= 0 or len(frame_ids) <= max_frames:
        return set(frame_ids)
    positions = np.linspace(0, len(frame_ids) - 1, int(max_frames), dtype=int)
    return {frame_ids[int(pos)] for pos in np.unique(positions)}


def eta_noise_summary(
    store: HDF5ResultStore,
    batch: str = "default",
    *,
    max_legacy_frame_reads: int = 8,
) -> dict[str, Any]:
    """Summarize eta noise (mm), drift and verdicts over the valid frames of a batch.

    The drift is the range of the frame means. Frames stored without scalar
    statistics must be read in full; only those among ``max_legacy_frame_reads``
    evenly spaced frames are read, or all of them if the limit is not positive.
    """
    frame_ids = store.list_frames(batch)
    eta_rms_values: list[float] = []
    frame_means: list[float] = []
    invalid_ratios: list[float] = []
    verdict_counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    sampled_legacy_ids = _sample_frame_ids(frame_ids, max_legacy_frame_reads)
    legacy_frame_reads = 0
    skipped_legacy_frames = 0
    for fid in frame_ids:
        attrs = store.read_frame_attrs(batch, fid)
        if attrs.get("status") != "ok":
            continue
        has_scalar_stats = "eta_mean_mm" in attrs and "eta_rms_mm" in attrs
        if has_scalar_stats:
            frame_means.append(float(attrs["eta_mean_mm"]))
            eta_rms_values.append(float(attrs["eta_rms_mm"]))
            invalid_ratios.append(float(attrs.get("invalid_ratio", np.nan)))
        elif fid in sampled_legacy_ids:
            eta = np.asarray(store.read_frame(batch, fid), dtype=np.float64)
            legacy_frame_reads += 1
            finite = np.isfinite(eta)
            if finite.any():
                vals = eta[finite]
                eta_rms_values.append(float(np.sqrt(np.nanmean(vals**2))))
                frame_means.append(float(np.nanmean(vals)))
            invalid_ratios.append(
                float(attrs.get("invalid_ratio", 1.0 - finite.sum() / finite.size))
            )
        else:
            skipped_legacy_frames += 1
            if "invalid_ratio" in attrs:
                invalid_ratios.append(float(attrs["invalid_ratio"]))
        verdict = str(attrs.get("qc_verdict", "PASS"))
        if verdict in verdict_counts:
            verdict_counts[verdict] += 1

    means = np.asarray(frame_means, dtype=np.float64)
    invalid = np.asarray(invalid_ratios, dtype=np.float64)
    rms = np.asarray(eta_rms_values, dtype=np.float64)
    drift = float(np.nanmax(means) - np.nanmin(means)) if means.size else float("nan")
    return {
        "frame_count": int(len(frame_ids)),
        "valid_frame_count": int(rms.size),
        "eta_noise_rms": float(np.sqrt(np.nanmean(rms**2))) if rms.size else float("nan"),
        "eta_noise_p95": float(np.nanpercentile(rms, 95)) if rms.size else float("nan"),
        "temporal_drift": drift,
        "invalid_ratio_mean": float(np.nanmean(invalid)) if invalid.size else float("nan"),
        "invalid_ratio_p95": float(np.nanpercentile(invalid, 95)) if invalid.size else float("nan"),
        "qc_verdict_counts": verdict_counts,
        "sampled": bool(skipped_legacy_frames),
        "legacy_frame_reads": int(legacy_frame_reads),
        "max_legacy_frame_reads": int(max_legacy_frame_reads),
        "sampled_frame_count": int(legacy_frame_reads if skipped_legacy_frames else len(frame_ids)),
        "skipped_legacy_frame_count": int(skipped_legacy_frames),
    }


def write_noise_summary(
    summary: dict[str, Any], json_path: Path, h5_path: Path | None = None
) -> None:
    """Write a noise summary to JSON and optionally to HDF5.

    The HDF5 file is written to a ``.qc.tmp`` sibling and atomically renamed;
    the temporary file is removed on failure.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    if h5_path is None:
        return

    import h5py

    from openfcd.io.result import atomic_replace, write_qc_summary_into

    h5_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = h5_path.with_suffix(h5_path.suffix + ".qc.tmp")
    try:
        with h5py.File(tmp, "w") as h5:
            write_qc_summary_into(h5, summary)
        atomic_replace(tmp, h5_path)
    except BaseException:
        # missing_ok: a temporary file that was never created must not mask
        # the real failure.
        tmp.unlink(missing_ok=True)
        raise


def eta_amplitude_stats(eta: np.ndarray) -> dict[str, float]:
    """Return the 95th percentile of abs(eta), the RMS and the peak-to-peak range."""
    vals = np.asarray(eta, dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.any():
        return {
            "eta_abs_p95": float("nan"),
            "eta_rms": float("nan"),
            "eta_peak_to_peak": float("nan"),
        }
    v = vals[finite]
    return {
        "eta_abs_p95": float(np.nanpercentile(np.abs(v), 95)),
        "eta_rms": float(np.sqrt(np.nanmean(v**2))),
        "eta_peak_to_peak": float(np.nanmax(v) - np.nanmin(v)),
    }


def parameter_sensitivity_report(
    eta: np.ndarray,
    attrs: dict[str, Any],
    *,
    perturbations: tuple[float, ...] = (-0.05, 0.05),
) -> dict[str, Any]:
    """Estimate sensitivity to calibration errors by rescaling a computed eta field.

    ``perturbations`` are relative changes applied to one parameter at a time.
    Eta scales as 1 / (alpha * h_eff * pixel_per_mm**2), and pixel_per_mm as
    1 / checker_cell_mm.
    """
    base = eta_amplitude_stats(eta)
    base_checker = float(attrs.get("checker_cell_mm", attrs.get("pattern_period_mm", 1.0)))
    base_px = float(attrs.get("pixel_per_mm", 1.0))
    base_h = float(attrs.get("h_p_eff_mm", 1.0))
    base_alpha = float(attrs.get("alpha", 1.0))
    params = {
        "checker_cell_mm": base_checker,
        "pixel_per_mm": base_px,
        "h_eff": base_h,
        "alpha": base_alpha,
    }
    rows: list[dict[str, float | str]] = []
    for name, base_value in params.items():
        for delta in perturbations:
            factor = 1.0 + float(delta)
            if name == "checker_cell_mm":
                scale = factor**2
            elif name == "pixel_per_mm":
                scale = factor**-2
            else:
                scale = factor**-1
            stats = eta_amplitude_stats(np.asarray(eta, dtype=np.float64) * scale)
            row: dict[str, float | str] = {
                "parameter": name,
                "relative_delta": float(delta),
                "scale_factor": float(scale),
            }
            row.update(stats)
            rows.append(row)
    return {
        "baseline": base,
        "baseline_parameters": params,
        "perturbations": rows,
    }


def save_qc_summary_figure(
    store: HDF5ResultStore,
    batch: str,
    frame_id: int,
    output: Path,
    *,
    image: np.ndarray | None = None,
) -> None:
    """Save a figure of the image, eta, QC maps and statistics of one frame."""
    # A figure without pyplot leaves the backend of a running GUI alone.
    from matplotlib.figure import Figure

    eta = store.read_frame(batch, frame_id)
    attrs = store.read_frame_attrs(batch, frame_id)
    qc_names = set(store.list_frame_qc(batch, frame_id))

    def qc_or_nan(name: str) -> np.ndarray:
        if name in qc_names:
            return store.read_frame_qc(batch, frame_id, name)
        return np.full_like(eta, np.nan, dtype=np.float64)

    panels = [
        (
            "image",
            image if image is not None else np.full_like(eta, np.nan, dtype=np.float64),
            "gray",
        ),
        ("eta", eta, "RdBu_r"),
        ("valid_mask", qc_or_nan("valid_mask"), "gray"),
        ("carrier_amplitude", qc_or_nan("carrier_amplitude"), "viridis"),
        ("phase_residual", qc_or_nan("phase_residual"), "magma"),
        ("poisson_residual", qc_or_nan("poisson_residual"), "magma"),
        ("curl_inconsistency", qc_or_nan("curl_inconsistency"), "RdBu_r"),
    ]
    fig = Figure(figsize=(12, 6), layout="constrained")
    axes = fig.subplots(2, 4)
    for ax, (title, arr, cmap) in zip(axes.ravel()[:7], panels):
        im = ax.imshow(arr, cmap=cmap)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    ax = axes.ravel()[7]
    ax.axis("off")
    lines = [
        f"QC: {attrs.get('qc_verdict', 'UNKNOWN')}",
        f"saturated: {float(attrs.get('saturated_ratio', np.nan)):.4g}",
        f"invalid: {float(attrs.get('invalid_ratio', np.nan)):.4g}",
        f"carrier median: {float(attrs.get('carrier_amp_median', np.nan)):.4g}",
        f"poisson rms: {float(attrs.get('poisson_residual_rms', np.nan)):.4g}",
        f"curl rms: {float(attrs.get('curl_inconsistency_rms', np.nan)):.4g}",
        f"phase residual rms: {float(attrs.get('phase_residual_rms', np.nan)):.4g}",
    ]
    reasons = str(attrs.get("qc_reasons", ""))
    if reasons:
        lines.append(reasons[:180])
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
