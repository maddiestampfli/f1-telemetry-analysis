"""Mathematically rigorous telemetry validation, boundary interpolation, and sector-anchored alignment.

Key engineering guarantees:
1. Validates physical channel bounds, sampling gaps, and lap coverage before alignment;
   rejects severely incomplete telemetry and surfaces explicit quality warnings otherwise.
2. Preserves missing telemetry channels (such as unpopulated DRS in 2026 Active Aero
   sessions) as NaN rather than silently coercing missing values to zero.
3. Synthesizes exact interpolated samples at t = 0.0, t = t_S1, t = t_S1 + t_S2, and
   t = lap_duration BEFORE trapezoidal distance integration, guaranteeing exact agreement
   with FIA sector timing loops even when sector lines fall mid-interval under heavy braking.
4. Clearly separates estimated wheel-speed-integrated distance from official homologated
   circuit length, and computes actual curve-vs-FIA checkpoint residuals in both anchored
   and raw speed-integration modes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CONTINUOUS_CHANNELS = ("speed", "throttle", "rpm")
DISCRETE_CHANNELS = ("brake", "n_gear", "drs")
DRS_ACTIVE_CODES = {10, 12, 14}

# Physical validity envelopes for F1 car telemetry channels
CHANNEL_BOUNDS: dict[str, tuple[float, float]] = {
    "speed": (0.0, 420.0),
    "throttle": (0.0, 105.0),
    "brake": (0.0, 105.0),
    "n_gear": (0.0, 8.0),
    "rpm": (0.0, 20000.0),
}

# Data quality thresholds
MIN_IN_LAP_SAMPLES = 15
MIN_LAP_COVERAGE_PCT = 80.0
WARN_GAP_SECONDS = 1.0
MAX_FATAL_GAP_SECONDS = 6.0


@dataclass
class TelemetryQualityReport:
    """Data quality & completeness diagnostics for a single lap's telemetry."""

    driver_name: str
    sample_count: int
    median_dt_s: float
    max_gap_s: float
    large_gap_count: int
    coverage_pct: float
    start_gap_s: float
    end_gap_s: float
    invalid_rows_dropped: int
    invalid_channel_details: dict[str, int]
    drs_available: bool
    drs_coverage_pct: float
    warnings: list[str] = field(default_factory=list)


@dataclass
class CheckpointVerification:
    """Comparison between calculated telemetry delta curve and official FIA timing at a loop."""

    name: str
    distance_m: float
    curve_delta_s: float
    fia_delta_s: float | None
    error_ms: float | None


@dataclass
class PreparedLapTelemetry:
    """Single-driver lap telemetry spanning exact [0.0, lap_duration] with distance integration."""

    driver_name: str
    lap_number: int
    lap_duration: float
    sector_1_time: float | None
    sector_2_time: float | None
    sector_3_time: float | None
    telemetry: pd.DataFrame
    raw_distance_total_m: float
    raw_distance_s1_m: float | None
    raw_distance_s2_m: float | None
    has_start_bracket: bool
    has_end_bracket: bool
    sample_count: int
    median_dt_s: float
    quality: TelemetryQualityReport


@dataclass
class AlignedComparison:
    """Distance-aligned telemetry, delta trace, track coordinates, and checkpoint residuals."""

    driver_a: str
    driver_b: str
    prep_a: PreparedLapTelemetry
    prep_b: PreparedLapTelemetry
    lap_a: pd.Series
    lap_b: pd.Series
    grid: pd.DataFrame
    ref_total_distance_m: float
    ref_s1_distance_m: float | None
    ref_s2_distance_m: float | None
    sector_anchored: bool
    alignment_mode: str
    raw_distance_drift_m: float
    raw_distance_drift_pct: float
    has_track_coords: bool
    checkpoints: dict[str, CheckpointVerification]
    quality_warnings: list[str]
    drs_available_a: bool
    drs_available_b: bool


def _interpolate_boundary_row(
    df: pd.DataFrame,
    target_t: float,
    lap_start: pd.Timestamp,
) -> tuple[dict[str, Any], bool]:
    """Build an exact sample at target_t using bracketing samples if present."""
    t_vals = df["elapsed_time"].to_numpy(dtype=float)
    before = df[df["elapsed_time"] <= target_t]
    after = df[df["elapsed_time"] >= target_t]

    has_bracket = (not before.empty) and (not after.empty)
    row: dict[str, Any] = {
        "elapsed_time": float(target_t),
        "date": lap_start + pd.to_timedelta(target_t, unit="s"),
    }

    if has_bracket:
        b_row = before.iloc[-1]
        a_row = after.iloc[0]
        t0 = float(b_row["elapsed_time"])
        t1 = float(a_row["elapsed_time"])
        frac = 0.0 if abs(t1 - t0) < 1e-9 else (target_t - t0) / (t1 - t0)

        for col in CONTINUOUS_CHANNELS:
            if col in df.columns:
                vb, va = b_row[col], a_row[col]
                if pd.notna(vb) and pd.notna(va):
                    row[col] = float(vb) + frac * (float(va) - float(vb))
                else:
                    row[col] = np.nan
        for col in DISCRETE_CHANNELS:
            if col in df.columns:
                vb = b_row[col]
                row[col] = float(vb) if pd.notna(vb) else np.nan
    else:
        nearest_idx = int(np.argmin(np.abs(t_vals - target_t)))
        n_row = df.iloc[nearest_idx]
        for col in CONTINUOUS_CHANNELS + DISCRETE_CHANNELS:
            if col in df.columns:
                v = n_row[col]
                row[col] = float(v) if pd.notna(v) else np.nan

    return row, has_bracket


def _validate_and_clean_channels(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, int, dict[str, int]]:
    """Validate physical ranges for core telemetry channels without silently zero-filling missing data."""
    work = df.copy()
    for col in ("speed", "throttle", "brake", "n_gear", "rpm"):
        if col not in work.columns:
            raise ValueError(f"Required telemetry channel '{col}' is missing from dataset.")
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if "drs" in work.columns:
        work["drs"] = pd.to_numeric(work["drs"], errors="coerce")
    else:
        work["drs"] = np.nan

    invalid_details: dict[str, int] = {}
    valid_mask = pd.Series(True, index=work.index)

    for col, (lo, hi) in CHANNEL_BOUNDS.items():
        col_vals = work[col]
        bad = col_vals.isna() | (col_vals < lo) | (col_vals > hi)
        bad_count = int(bad.sum())
        if bad_count > 0:
            invalid_details[col] = bad_count
            valid_mask &= ~bad

    dropped = int((~valid_mask).sum())
    cleaned = work[valid_mask].copy().reset_index(drop=True)
    return cleaned, dropped, invalid_details


def prepare_lap_telemetry(
    raw_telemetry: pd.DataFrame,
    lap_row: pd.Series,
    driver_name: str,
) -> PreparedLapTelemetry:
    """Validate, bracket, insert exact sector-boundary nodes, and integrate lap distance."""
    if raw_telemetry is None or raw_telemetry.empty:
        raise ValueError(f"No telemetry data available for {driver_name}.")

    lap_start = pd.to_datetime(lap_row["date_start"], utc=True)
    lap_dur = float(lap_row["lap_duration"])
    if not np.isfinite(lap_dur) or lap_dur <= 0:
        raise ValueError(f"Invalid lap duration ({lap_dur}) for {driver_name}.")

    df = raw_telemetry.copy()
    df["date"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["date"])
    df["elapsed_time"] = (df["date"] - lap_start).dt.total_seconds()
    df = df.sort_values("elapsed_time").drop_duplicates(subset=["elapsed_time"]).reset_index(drop=True)

    # Restrict validation diagnostics to the lap window +- 3s so unrelated samples don't skew counts
    near_lap = df[(df["elapsed_time"] >= -3.0) & (df["elapsed_time"] <= lap_dur + 3.0)].copy()
    cleaned, invalid_dropped, invalid_details = _validate_and_clean_channels(near_lap)

    in_lap = cleaned[(cleaned["elapsed_time"] >= 0.0) & (cleaned["elapsed_time"] <= lap_dur)].copy()
    if len(in_lap) < MIN_IN_LAP_SAMPLES:
        raise ValueError(
            f"Unreliable telemetry for {driver_name}: only {len(in_lap)} valid samples inside lap "
            f"(minimum required: {MIN_IN_LAP_SAMPLES})."
        )

    t_in = in_lap["elapsed_time"].to_numpy(dtype=float)
    in_diffs = np.diff(t_in)
    median_dt = float(np.median(in_diffs))
    max_internal_gap = float(np.max(in_diffs)) if len(in_diffs) > 0 else lap_dur
    large_gap_count = int(np.sum(in_diffs > WARN_GAP_SECONDS))

    # Synthesize exact endpoints at t = 0.0 and t = lap_dur
    start_row, has_start_bracket = _interpolate_boundary_row(cleaned, 0.0, lap_start)
    end_row, has_end_bracket = _interpolate_boundary_row(cleaned, lap_dur, lap_start)

    start_gap_s = 0.0 if has_start_bracket else float(t_in[0])
    end_gap_s = 0.0 if has_end_bracket else float(lap_dur - t_in[-1])
    max_gap_s = max(max_internal_gap, start_gap_s, end_gap_s)

    observed_span = float(t_in[-1] - t_in[0])
    if has_start_bracket:
        observed_span += float(t_in[0])
    if has_end_bracket:
        observed_span += float(lap_dur - t_in[-1])
    coverage_pct = min(100.0, max(0.0, (observed_span / lap_dur) * 100.0))

    # Reject severely incomplete or gapped laps instead of silently fabricating telemetry
    if coverage_pct < MIN_LAP_COVERAGE_PCT:
        raise ValueError(
            f"Incomplete telemetry coverage for {driver_name} ({coverage_pct:.1f}% of lap covered; "
            f"minimum required: {MIN_LAP_COVERAGE_PCT:.0f}%)."
        )
    if max_gap_s > MAX_FATAL_GAP_SECONDS:
        raise ValueError(
            f"Telemetry dropout detected for {driver_name}: largest gap is {max_gap_s:.2f}s "
            f"(exceeds {MAX_FATAL_GAP_SECONDS:.1f}s reliability limit)."
        )

    # DRS availability check (never fill missing DRS with zero!)
    drs_non_null = int(in_lap["drs"].notna().sum())
    drs_available = drs_non_null > 0
    drs_coverage_pct = (drs_non_null / len(in_lap)) * 100.0

    warnings: list[str] = []
    if max_gap_s > WARN_GAP_SECONDS:
        warnings.append(
            f"{driver_name}: sampling gap up to {max_gap_s:.2f}s detected "
            f"({large_gap_count} interval(s) > {WARN_GAP_SECONDS:.1f}s)."
        )
    if not has_start_bracket or not has_end_bracket:
        missing_ends = []
        if not has_start_bracket:
            missing_ends.append(f"start (+{start_gap_s:.2f}s)")
        if not has_end_bracket:
            missing_ends.append(f"finish (-{end_gap_s:.2f}s)")
        warnings.append(
            f"{driver_name}: unbracketed lap boundary at {', '.join(missing_ends)}; "
            "endpoint extrapolated from nearest sample."
        )
    if invalid_dropped > 0:
        detail_str = ", ".join(f"{k}: {v}" for k, v in invalid_details.items())
        warnings.append(f"{driver_name}: filtered {invalid_dropped} invalid/out-of-range row(s) ({detail_str}).")
    if not drs_available:
        warnings.append(
            f"{driver_name}: DRS channel is unpopulated in source telemetry (marked unavailable, not zero)."
        )
    elif drs_coverage_pct < 95.0:
        warnings.append(
            f"{driver_name}: DRS channel partially missing ({drs_coverage_pct:.1f}% populated; gaps preserved as missing)."
        )

    quality = TelemetryQualityReport(
        driver_name=driver_name,
        sample_count=len(in_lap),
        median_dt_s=median_dt,
        max_gap_s=max_gap_s,
        large_gap_count=large_gap_count,
        coverage_pct=round(coverage_pct, 1),
        start_gap_s=round(start_gap_s, 3),
        end_gap_s=round(end_gap_s, 3),
        invalid_rows_dropped=invalid_dropped,
        invalid_channel_details=invalid_details,
        drs_available=drs_available,
        drs_coverage_pct=round(drs_coverage_pct, 1),
        warnings=warnings,
    )

    # Parse FIA sector split times
    s1 = float(lap_row["duration_sector_1"]) if pd.notna(lap_row.get("duration_sector_1")) else None
    s2 = float(lap_row["duration_sector_2"]) if pd.notna(lap_row.get("duration_sector_2")) else None
    s3 = float(lap_row["duration_sector_3"]) if pd.notna(lap_row.get("duration_sector_3")) else None

    keep_cols = ["date", "elapsed_time", "speed", "throttle", "brake", "n_gear", "rpm", "drs"]
    interior = in_lap[(in_lap["elapsed_time"] > 1e-6) & (in_lap["elapsed_time"] < lap_dur - 1e-6)][keep_cols]

    # Synthesize exact nodes at t = 0.0, t = t_S1, t = t_S1 + t_S2, and t = lap_dur BEFORE integration
    synthetic_rows = [start_row, end_row]
    existing_times = interior["elapsed_time"].to_numpy(dtype=float)

    sector_targets: list[float] = []
    if s1 is not None and 1e-4 < s1 < lap_dur - 1e-4:
        sector_targets.append(s1)
    if s1 is not None and s2 is not None and 1e-4 < (s1 + s2) < lap_dur - 1e-4:
        sector_targets.append(s1 + s2)

    for st_target in sector_targets:
        if len(existing_times) == 0 or np.min(np.abs(existing_times - st_target)) > 1e-6:
            sec_row, _ = _interpolate_boundary_row(cleaned, st_target, lap_start)
            synthetic_rows.append(sec_row)

    combined = pd.concat(
        [interior, pd.DataFrame(synthetic_rows)[keep_cols]],
        ignore_index=True,
    )
    combined = combined.sort_values("elapsed_time").drop_duplicates(subset=["elapsed_time"]).reset_index(drop=True)
    combined["driver_name"] = driver_name
    combined["lap_number"] = int(lap_row["lap_number"])

    # Trapezoidal integration of wheel speed (km/h -> m/s) over exact [0, lap_dur]
    t = combined["elapsed_time"].to_numpy(dtype=float)
    v_ms = combined["speed"].to_numpy(dtype=float) / 3.6
    dt = np.diff(t)
    ds = 0.5 * (v_ms[:-1] + v_ms[1:]) * dt
    raw_dist = np.concatenate(([0.0], np.cumsum(ds)))

    total_dist = float(raw_dist[-1])
    if total_dist <= 100.0:
        raise ValueError(f"Integrated lap distance ({total_dist:.1f} m) is too short for {driver_name}.")

    combined["raw_distance_m"] = raw_dist
    combined["raw_progress_pct"] = (raw_dist / total_dist) * 100.0

    # Because exact sector-boundary nodes were inserted prior to integration, lookup is exact
    raw_s1 = float(np.interp(s1, t, raw_dist)) if (s1 is not None and 0 < s1 < lap_dur) else None
    raw_s2 = (
        float(np.interp(s1 + s2, t, raw_dist))
        if (s1 is not None and s2 is not None and 0 < (s1 + s2) < lap_dur)
        else None
    )

    return PreparedLapTelemetry(
        driver_name=driver_name,
        lap_number=int(lap_row["lap_number"]),
        lap_duration=lap_dur,
        sector_1_time=s1,
        sector_2_time=s2,
        sector_3_time=s3,
        telemetry=combined,
        raw_distance_total_m=total_dist,
        raw_distance_s1_m=raw_s1,
        raw_distance_s2_m=raw_s2,
        has_start_bracket=has_start_bracket,
        has_end_bracket=has_end_bracket,
        sample_count=len(in_lap),
        median_dt_s=median_dt,
        quality=quality,
    )


def _enforce_strictly_increasing(values: np.ndarray) -> np.ndarray:
    """Guarantee strict monotonicity for 1D interpolation without distorting distance."""
    arr = values.astype(float).copy()
    for i in range(1, len(arr)):
        if arr[i] <= arr[i - 1]:
            arr[i] = arr[i - 1] + 1e-6
    return arr


def _interp_step(x_target: np.ndarray, x_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
    """Zero-order hold (previous-sample) interpolation for discrete channels (gear, brake, DRS)."""
    idx = np.searchsorted(x_src, x_target, side="right") - 1
    idx = np.clip(idx, 0, len(y_src) - 1)
    return y_src[idx]


def _encode_drs_active(values: np.ndarray) -> np.ndarray:
    """Convert raw OpenF1 DRS codes to 1.0 (active), 0.0 (inactive), or np.nan (missing)."""
    out = np.full(len(values), np.nan, dtype=float)
    valid = ~np.isnan(values)
    if np.any(valid):
        codes = np.rint(values[valid]).astype(int)
        out[valid] = np.isin(codes, list(DRS_ACTIVE_CODES)).astype(float)
    return out


def _align_location_to_grid(
    location_df: pd.DataFrame | None,
    lap_row: pd.Series,
    time_on_grid: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Map (x, y, z) track coordinates onto the common distance grid via lap elapsed time."""
    if location_df is None or location_df.empty:
        return None, None, None

    lap_start = pd.to_datetime(lap_row["date_start"], utc=True)
    lap_dur = float(lap_row["lap_duration"])
    loc = location_df.copy()
    loc["date"] = pd.to_datetime(loc["date"], format="mixed", utc=True, errors="coerce")
    loc["elapsed_time"] = (loc["date"] - lap_start).dt.total_seconds()
    loc = loc.dropna(subset=["elapsed_time", "x", "y"])
    loc = loc[(loc["x"] != 0) | (loc["y"] != 0)]
    loc = loc[(loc["elapsed_time"] >= -3.0) & (loc["elapsed_time"] <= lap_dur + 3.0)]
    loc = loc.sort_values("elapsed_time").drop_duplicates(subset=["elapsed_time"])

    if len(loc) < 10:
        return None, None, None

    t_loc = loc["elapsed_time"].to_numpy(dtype=float)
    x_grid = np.interp(time_on_grid, t_loc, loc["x"].to_numpy(dtype=float))
    y_grid = np.interp(time_on_grid, t_loc, loc["y"].to_numpy(dtype=float))
    z_grid = (
        np.interp(time_on_grid, t_loc, loc["z"].to_numpy(dtype=float))
        if "z" in loc.columns and loc["z"].notna().any()
        else np.zeros_like(x_grid)
    )
    return x_grid, y_grid, z_grid


def align_driver_pair(
    prep_a: PreparedLapTelemetry,
    lap_a: pd.Series,
    prep_b: PreparedLapTelemetry,
    lap_b: pd.Series,
    loc_a: pd.DataFrame | None = None,
    loc_b: pd.DataFrame | None = None,
    sector_anchored: bool = True,
    n_grid: int = 1000,
) -> AlignedComparison:
    """Align two drivers onto a shared estimated track-distance grid (m) and compute deltas.

    Sign convention:
      delta_s = time_b - time_a
      - Negative (< 0): Driver B is ahead of Driver A (faster).
      - Positive (> 0): Driver A is ahead of Driver B (faster).
    """
    can_anchor_sectors = (
        sector_anchored
        and prep_a.raw_distance_s1_m is not None
        and prep_a.raw_distance_s2_m is not None
        and prep_b.raw_distance_s1_m is not None
        and prep_b.raw_distance_s2_m is not None
        and 0 < prep_a.raw_distance_s1_m < prep_a.raw_distance_s2_m < prep_a.raw_distance_total_m
        and 0 < prep_b.raw_distance_s1_m < prep_b.raw_distance_s2_m < prep_b.raw_distance_total_m
    )

    if can_anchor_sectors:
        s1_a, s2_a, tot_a = prep_a.raw_distance_s1_m, prep_a.raw_distance_s2_m, prep_a.raw_distance_total_m
        s1_b, s2_b, tot_b = prep_b.raw_distance_s1_m, prep_b.raw_distance_s2_m, prep_b.raw_distance_total_m

        ref_s1 = 0.5 * (s1_a + s1_b)
        ref_s2 = ref_s1 + 0.5 * ((s2_a - s1_a) + (s2_b - s1_b))
        ref_total = ref_s2 + 0.5 * ((tot_a - s2_a) + (tot_b - s2_b))

        aligned_a = np.interp(
            prep_a.telemetry["raw_distance_m"].to_numpy(dtype=float),
            [0.0, s1_a, s2_a, tot_a],
            [0.0, ref_s1, ref_s2, ref_total],
        )
        aligned_b = np.interp(
            prep_b.telemetry["raw_distance_m"].to_numpy(dtype=float),
            [0.0, s1_b, s2_b, tot_b],
            [0.0, ref_s1, ref_s2, ref_total],
        )
        alignment_mode = "Sector-Anchored Estimated Distance"
        effective_anchored = True
    else:
        # Unanchored global normalization onto shared mean wheel-speed integrated distance
        ref_total = 0.5 * (prep_a.raw_distance_total_m + prep_b.raw_distance_total_m)
        aligned_a = (prep_a.telemetry["raw_distance_m"].to_numpy(dtype=float) / prep_a.raw_distance_total_m) * ref_total
        aligned_b = (prep_b.telemetry["raw_distance_m"].to_numpy(dtype=float) / prep_b.raw_distance_total_m) * ref_total

        ref_s1 = (
            0.5
            * (
                (prep_a.raw_distance_s1_m / prep_a.raw_distance_total_m) * ref_total
                + (prep_b.raw_distance_s1_m / prep_b.raw_distance_total_m) * ref_total
            )
            if (prep_a.raw_distance_s1_m and prep_b.raw_distance_s1_m)
            else None
        )
        ref_s2 = (
            0.5
            * (
                (prep_a.raw_distance_s2_m / prep_a.raw_distance_total_m) * ref_total
                + (prep_b.raw_distance_s2_m / prep_b.raw_distance_total_m) * ref_total
            )
            if (prep_a.raw_distance_s2_m and prep_b.raw_distance_s2_m)
            else None
        )
        alignment_mode = "Raw Speed-Integrated Distance (Unanchored)"
        effective_anchored = False

    prep_a.telemetry = prep_a.telemetry.copy()
    prep_b.telemetry = prep_b.telemetry.copy()
    prep_a.telemetry["distance_m"] = aligned_a
    prep_b.telemetry["distance_m"] = aligned_b
    prep_a.telemetry["lap_progress_pct"] = (aligned_a / ref_total) * 100.0
    prep_b.telemetry["lap_progress_pct"] = (aligned_b / ref_total) * 100.0

    # Build common spatial grid including exact sector checkpoints
    base_grid = np.linspace(0.0, ref_total, n_grid)
    extra_pts = [p for p in (ref_s1, ref_s2) if p is not None and 0.0 < p < ref_total]
    d_grid = np.unique(np.concatenate([base_grid, np.array(extra_pts, dtype=float)]))

    dist_a_mono = _enforce_strictly_increasing(aligned_a)
    dist_b_mono = _enforce_strictly_increasing(aligned_b)

    t_a = prep_a.telemetry["elapsed_time"].to_numpy(dtype=float)
    t_b = prep_b.telemetry["elapsed_time"].to_numpy(dtype=float)

    time_a_grid = np.interp(d_grid, dist_a_mono, t_a)
    time_b_grid = np.interp(d_grid, dist_b_mono, t_b)
    delta_s = time_b_grid - time_a_grid

    # Instantaneous rate of delta change (seconds gained/lost per 100 m), smoothed over ~75 m
    raw_rate = np.gradient(delta_s, d_grid) * 100.0
    step_m = ref_total / max(len(d_grid) - 1, 1)
    win = max(5, int(round(75.0 / max(step_m, 1.0))))
    if win % 2 == 0:
        win += 1
    smooth_rate = pd.Series(raw_rate).rolling(win, center=True, min_periods=1).mean().to_numpy()

    speed_a_grid = np.interp(d_grid, dist_a_mono, prep_a.telemetry["speed"].to_numpy(dtype=float))
    speed_b_grid = np.interp(d_grid, dist_b_mono, prep_b.telemetry["speed"].to_numpy(dtype=float))
    throttle_a_grid = np.interp(d_grid, dist_a_mono, prep_a.telemetry["throttle"].to_numpy(dtype=float))
    throttle_b_grid = np.interp(d_grid, dist_b_mono, prep_b.telemetry["throttle"].to_numpy(dtype=float))
    rpm_a_grid = np.interp(d_grid, dist_a_mono, prep_a.telemetry["rpm"].to_numpy(dtype=float))
    rpm_b_grid = np.interp(d_grid, dist_b_mono, prep_b.telemetry["rpm"].to_numpy(dtype=float))

    brake_a_grid = (_interp_step(d_grid, dist_a_mono, prep_a.telemetry["brake"].to_numpy(dtype=float)) > 0).astype(int)
    brake_b_grid = (_interp_step(d_grid, dist_b_mono, prep_b.telemetry["brake"].to_numpy(dtype=float)) > 0).astype(int)
    gear_a_grid = np.rint(_interp_step(d_grid, dist_a_mono, prep_a.telemetry["n_gear"].to_numpy(dtype=float))).astype(int)
    gear_b_grid = np.rint(_interp_step(d_grid, dist_b_mono, prep_b.telemetry["n_gear"].to_numpy(dtype=float))).astype(int)

    # Preserve missing DRS as NaN rather than coercing to 0
    if prep_a.quality.drs_available:
        drs_a_raw = _interp_step(d_grid, dist_a_mono, prep_a.telemetry["drs"].to_numpy(dtype=float))
        drs_a_active = _encode_drs_active(drs_a_raw)
    else:
        drs_a_active = np.full(len(d_grid), np.nan, dtype=float)

    if prep_b.quality.drs_available:
        drs_b_raw = _interp_step(d_grid, dist_b_mono, prep_b.telemetry["drs"].to_numpy(dtype=float))
        drs_b_active = _encode_drs_active(drs_b_raw)
    else:
        drs_b_active = np.full(len(d_grid), np.nan, dtype=float)

    if ref_s1 is not None and ref_s2 is not None:
        sector_idx = np.where(d_grid <= ref_s1, 1, np.where(d_grid <= ref_s2, 2, 3))
    else:
        sector_idx = np.where(d_grid <= ref_total / 3.0, 1, np.where(d_grid <= 2.0 * ref_total / 3.0, 2, 3))

    x_grid, y_grid, z_grid = _align_location_to_grid(loc_a, lap_a, time_a_grid)
    if x_grid is None:
        x_grid, y_grid, z_grid = _align_location_to_grid(loc_b, lap_b, time_b_grid)
    has_track = x_grid is not None

    grid_df = pd.DataFrame(
        {
            "distance_m": d_grid,
            "lap_progress_pct": (d_grid / ref_total) * 100.0,
            "sector": sector_idx,
            "time_a_s": time_a_grid,
            "time_b_s": time_b_grid,
            "delta_s": delta_s,
            "delta_rate_s_per_100m": smooth_rate,
            "speed_a": speed_a_grid,
            "speed_b": speed_b_grid,
            "speed_delta_kmh": speed_b_grid - speed_a_grid,
            "throttle_a": throttle_a_grid,
            "throttle_b": throttle_b_grid,
            "brake_a": brake_a_grid,
            "brake_b": brake_b_grid,
            "gear_a": gear_a_grid,
            "gear_b": gear_b_grid,
            "rpm_a": rpm_a_grid,
            "rpm_b": rpm_b_grid,
            "drs_a": drs_a_active,
            "drs_b": drs_b_active,
        }
    )
    if has_track and x_grid is not None and y_grid is not None and z_grid is not None:
        grid_df["x"] = x_grid
        grid_df["y"] = y_grid
        grid_df["z"] = z_grid

    # Compute actual curve values vs official FIA timing at every checkpoint
    s1_fia = (
        float(prep_b.sector_1_time - prep_a.sector_1_time)
        if (prep_a.sector_1_time is not None and prep_b.sector_1_time is not None)
        else None
    )
    s2_fia = (
        float((prep_b.sector_1_time + prep_b.sector_2_time) - (prep_a.sector_1_time + prep_a.sector_2_time))
        if (
            s1_fia is not None
            and prep_a.sector_2_time is not None
            and prep_b.sector_2_time is not None
        )
        else None
    )
    fin_fia = float(prep_b.lap_duration - prep_a.lap_duration)

    checkpoints: dict[str, CheckpointVerification] = {
        "start": CheckpointVerification(
            name="Start",
            distance_m=0.0,
            curve_delta_s=float(delta_s[0]),
            fia_delta_s=0.0,
            error_ms=float(delta_s[0] * 1000.0),
        )
    }
    if ref_s1 is not None:
        idx1 = int(np.argmin(np.abs(d_grid - ref_s1)))
        c1 = float(delta_s[idx1])
        checkpoints["s1"] = CheckpointVerification(
            name="S1",
            distance_m=float(d_grid[idx1]),
            curve_delta_s=c1,
            fia_delta_s=s1_fia,
            error_ms=((c1 - s1_fia) * 1000.0) if s1_fia is not None else None,
        )
    if ref_s2 is not None:
        idx2 = int(np.argmin(np.abs(d_grid - ref_s2)))
        c2 = float(delta_s[idx2])
        checkpoints["s2"] = CheckpointVerification(
            name="S2",
            distance_m=float(d_grid[idx2]),
            curve_delta_s=c2,
            fia_delta_s=s2_fia,
            error_ms=((c2 - s2_fia) * 1000.0) if s2_fia is not None else None,
        )
    c_fin = float(delta_s[-1])
    checkpoints["finish"] = CheckpointVerification(
        name="Finish",
        distance_m=float(d_grid[-1]),
        curve_delta_s=c_fin,
        fia_delta_s=fin_fia,
        error_ms=(c_fin - fin_fia) * 1000.0,
    )

    drift_m = prep_b.raw_distance_total_m - prep_a.raw_distance_total_m
    drift_pct = (drift_m / ref_total) * 100.0

    quality_warnings = list(prep_a.quality.warnings) + list(prep_b.quality.warnings)
    if not has_track:
        quality_warnings.append("Track coordinate telemetry (/v1/location) unavailable for this lap pair; Circuit Map disabled.")
    if abs(drift_pct) > 2.5:
        quality_warnings.append(
            f"Large raw integrated distance divergence ({drift_m:+.1f} m / {drift_pct:+.2f}%) between drivers; "
            "interpret spatial alignment with caution."
        )

    return AlignedComparison(
        driver_a=prep_a.driver_name,
        driver_b=prep_b.driver_name,
        prep_a=prep_a,
        prep_b=prep_b,
        lap_a=lap_a,
        lap_b=lap_b,
        grid=grid_df,
        ref_total_distance_m=ref_total,
        ref_s1_distance_m=ref_s1,
        ref_s2_distance_m=ref_s2,
        sector_anchored=effective_anchored,
        alignment_mode=alignment_mode,
        raw_distance_drift_m=drift_m,
        raw_distance_drift_pct=drift_pct,
        has_track_coords=has_track,
        checkpoints=checkpoints,
        quality_warnings=quality_warnings,
        drs_available_a=prep_a.quality.drs_available,
        drs_available_b=prep_b.quality.drs_available,
    )
