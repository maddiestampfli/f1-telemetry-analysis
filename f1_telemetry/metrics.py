"""Motorsport performance metrics, corner/braking-zone decomposition, and race engineering brief.

Engineering principles enforced here:
- Strictly separates Direct FIA / OpenF1 Timing Data from Derived Telemetry Estimates.
- Preserves missing channels (e.g., unpopulated DRS in 2026 Active Aero sessions) as None/Unavailable.
- Quantifies telemetry sampling uncertainty directly from actual median sampling interval (~3.7 Hz).
- Separates observed telemetry differences from engineering hypotheses (setup, technique, tow, ERS).
- Labels detected speed minima honestly by chronological zone and estimated track distance rather
  than assigning unverified official FIA turn numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from f1_telemetry.alignment import DRS_ACTIVE_CODES, AlignedComparison, PreparedLapTelemetry

GRAVITY_MS2 = 9.80665


def format_lap_time(seconds: float | None) -> str:
    """Format lap duration in standard FIA timing notation (e.g., 1:29.841)."""
    if seconds is None or pd.isna(seconds):
        return "—"
    sec = float(seconds)
    mins = int(sec // 60)
    rem = sec - mins * 60
    if mins > 0:
        return f"{mins}:{rem:06.3f}"
    return f"{rem:.3f}s"


def format_delta(seconds: float | None, decimals: int = 3) -> str:
    """Format signed time delta (e.g., -0.426s or +0.104s)."""
    if seconds is None or pd.isna(seconds):
        return "—"
    val = float(seconds)
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.{decimals}f}s"


def get_season_regulation_note(year: int | None) -> str:
    """Return accurate season-specific telemetry/regulation context (including 2026 Active Aero)."""
    if year is not None and year >= 2026:
        return (
            "2026 Active Aerodynamics regulations replaced legacy DRS with movable front/rear aero modes "
            "(Straight-Line / Cornering modes) and Manual Override Mode. Public OpenF1 car_data retains the "
            "legacy 'drs' column as null/unpopulated in 2026 sessions; aero deployment is marked unavailable "
            "rather than zero."
        )
    return (
        "2023–2025 regulations used rear-wing DRS. OpenF1 car_data encodes DRS state via FIA integer flags "
        "(codes 10, 12, 14 indicate DRS active; missing values are preserved as unavailable)."
    )


def compute_sampling_uncertainty(comparison: AlignedComparison) -> dict[str, float]:
    """Estimate spatial and braking-event uncertainty from the actual telemetry sampling interval."""
    dt_mean = 0.5 * (comparison.prep_a.median_dt_s + comparison.prep_b.median_dt_s)
    # One-sided discretization step at 300 km/h (83.33 m/s) and 150 km/h (41.67 m/s)
    step_300_m = (300.0 / 3.6) * dt_mean
    step_150_m = (150.0 / 3.6) * dt_mean
    # Half-step per driver combined in quadrature for a paired driver-to-driver event delta
    brake_delta_uncert_m = round(0.5 * step_300_m * (2.0**0.5), 1)
    apex_pos_uncert_m = round(0.5 * step_150_m, 1)
    hz = round(1.0 / max(dt_mean, 1e-3), 1)
    return {
        "median_dt_ms": round(dt_mean * 1000.0, 0),
        "approx_hz": hz,
        "step_at_300kmh_m": round(step_300_m, 1),
        "brake_point_delta_uncert_m": brake_delta_uncert_m,
        "apex_pos_uncert_m": apex_pos_uncert_m,
    }


def compute_driver_metrics(prep: PreparedLapTelemetry, lap_row: pd.Series) -> dict[str, Any]:
    """Compute direct FIA values and derived telemetry estimates for a single driver's lap."""
    tel = prep.telemetry.sort_values("elapsed_time")
    t = tel["elapsed_time"].to_numpy(dtype=float)
    speed = tel["speed"].to_numpy(dtype=float)
    throttle = tel["throttle"].to_numpy(dtype=float)
    brake = tel["brake"].to_numpy(dtype=float)
    gear = tel["n_gear"].to_numpy(dtype=float)
    rpm = tel["rpm"].to_numpy(dtype=float)
    drs = tel["drs"].to_numpy(dtype=float)

    dt = np.diff(t)
    duration = float(dt.sum())
    if duration <= 0:
        raise ValueError(f"Zero telemetry duration for {prep.driver_name}.")

    # Time-weighted trapezoidal mean speed
    mean_speed = float(np.sum(0.5 * (speed[:-1] + speed[1:]) * dt) / duration)

    # Mutually exclusive driving input duty cycle on exact [0, lap_duration]
    t_mid = 0.5 * (throttle[:-1] + throttle[1:])
    b_on = brake[:-1] > 0

    braking_time = float(dt[b_on].sum())
    full_throttle_time = float(dt[(~b_on) & (t_mid >= 99.0)].sum())
    coast_time = float(dt[(~b_on) & (t_mid < 1.0)].sum())
    partial_throttle_time = max(0.0, duration - braking_time - full_throttle_time - coast_time)

    # DRS active % — NEVER fabricate 0.0% when DRS channel is unpopulated
    drs_pct: float | None
    if prep.quality.drs_available:
        valid_drs_intervals = ~np.isnan(drs[:-1])
        valid_drs_time = float(dt[valid_drs_intervals].sum())
        if valid_drs_time > 0:
            active_mask = valid_drs_intervals & np.isin(
                np.where(valid_drs_intervals, np.rint(np.nan_to_num(drs[:-1])).astype(int), -1),
                list(DRS_ACTIVE_CODES),
            )
            drs_pct = round(float(dt[active_mask].sum()) / valid_drs_time * 100.0, 1)
        else:
            drs_pct = None
    else:
        drs_pct = None

    top_gear_time = float(dt[np.rint(gear[:-1]).astype(int) >= 8].sum())

    gear_int = np.rint(gear).astype(int)
    gear_shifts = int(np.sum(np.diff(gear_int) != 0))

    # Estimated longitudinal acceleration / braking deceleration (g) from smoothed speed derivative
    speed_ms = speed / 3.6
    if len(speed_ms) >= 5:
        smooth_v = pd.Series(speed_ms).rolling(3, center=True, min_periods=1).mean().to_numpy()
        accel_ms2 = np.gradient(smooth_v, t)
        accel_g = accel_ms2 / GRAVITY_MS2
        peak_braking_g = float(abs(np.min(accel_g)))
        peak_accel_g = float(max(0.0, np.max(accel_g)))
    else:
        peak_braking_g = 0.0
        peak_accel_g = 0.0

    raw_comp = str(lap_row.get("compound", "UNAVAILABLE") or "UNAVAILABLE").upper()

    return {
        # Direct FIA / OpenF1 values
        "Driver": prep.driver_name,
        "Lap #": prep.lap_number,
        "Lap Time (s)": round(prep.lap_duration, 3),
        "Lap Time": format_lap_time(prep.lap_duration),
        "Sector 1 (s)": round(prep.sector_1_time, 3) if prep.sector_1_time is not None else None,
        "Sector 2 (s)": round(prep.sector_2_time, 3) if prep.sector_2_time is not None else None,
        "Sector 3 (s)": round(prep.sector_3_time, 3) if prep.sector_3_time is not None else None,
        "Speed Trap (km/h)": float(lap_row["st_speed"]) if pd.notna(lap_row.get("st_speed")) else None,
        "I1 Speed (km/h)": float(lap_row["i1_speed"]) if pd.notna(lap_row.get("i1_speed")) else None,
        "I2 Speed (km/h)": float(lap_row["i2_speed"]) if pd.notna(lap_row.get("i2_speed")) else None,
        "Compound": raw_comp,
        "Tyre Age (laps)": int(lap_row["tyre_age"]) if pd.notna(lap_row.get("tyre_age")) else None,
        # Derived telemetry estimates
        "Peak Speed (km/h)": round(float(np.max(speed)), 1),
        "Min Speed (km/h)": round(float(np.min(speed)), 1),
        "Est. Mean Speed (km/h)": round(mean_speed, 2),
        "Full Throttle (%)": round(full_throttle_time / duration * 100.0, 1),
        "Partial Throttle (%)": round(partial_throttle_time / duration * 100.0, 1),
        "Coasting (%)": round(coast_time / duration * 100.0, 1),
        "Braking (%)": round(braking_time / duration * 100.0, 1),
        "Est. Braking Time (s)": round(braking_time, 2),
        "DRS Active (%)": drs_pct,
        "Gear Shifts": gear_shifts,
        "Gear 8 (%)": round(top_gear_time / duration * 100.0, 1),
        "Max RPM": int(round(float(np.max(rpm)))),
        "Est. Peak Braking (g)": round(peak_braking_g, 2),
        "Est. Peak Accel (g)": round(peak_accel_g, 2),
        "Est. Integrated Dist (m)": round(prep.raw_distance_total_m, 1),
        "Telemetry Samples": prep.sample_count,
        "Max Sampling Gap (s)": round(prep.quality.max_gap_s, 2),
    }


def detect_corners_and_braking_zones(
    comparison: AlignedComparison,
    min_prominence_kmh: float = 20.0,
    min_separation_m: float = 160.0,
    max_apex_speed_kmh: float = 265.0,
) -> pd.DataFrame:
    """Detect shared corner / braking zones along the aligned estimated distance grid.

    Zones are numbered chronologically (Z1, Z2, ...) with estimated distance and sector
    rather than assigning unverified official FIA corner numbers. All zone deltas, braking
    points, and apex speeds are derived estimates subject to ~3.7 Hz sampling uncertainty.
    """
    g = comparison.grid
    d = g["distance_m"].to_numpy(dtype=float)
    ref_total = comparison.ref_total_distance_m
    step_m = ref_total / max(len(d) - 1, 1)

    mean_speed = 0.5 * (g["speed_a"].to_numpy(dtype=float) + g["speed_b"].to_numpy(dtype=float))
    smooth_win = max(3, int(round(40.0 / max(step_m, 1.0))))
    if smooth_win % 2 == 0:
        smooth_win += 1
    smooth_speed = pd.Series(mean_speed).rolling(smooth_win, center=True, min_periods=1).mean().to_numpy()

    candidates: list[tuple[int, float]] = []
    look_pts = max(5, int(round(120.0 / max(step_m, 1.0))))
    for i in range(2, len(smooth_speed) - 2):
        if smooth_speed[i] <= smooth_speed[i - 1] and smooth_speed[i] <= smooth_speed[i + 1]:
            if smooth_speed[i] > max_apex_speed_kmh:
                continue
            lo = max(0, i - look_pts)
            hi = min(len(smooth_speed), i + look_pts + 1)
            left_peak = float(np.max(smooth_speed[lo : i + 1]))
            right_peak = float(np.max(smooth_speed[i:hi]))
            prominence = min(left_peak, right_peak) - float(smooth_speed[i])
            if prominence >= min_prominence_kmh:
                candidates.append((i, float(smooth_speed[i])))

    candidates.sort(key=lambda item: item[1])
    selected_indices: list[int] = []
    for idx, _spd in candidates:
        dist_i = d[idx]
        if all(abs(dist_i - d[s]) >= min_separation_m for s in selected_indices):
            selected_indices.append(idx)

    selected_indices.sort()
    if not selected_indices:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for zone_num, apex_idx in enumerate(selected_indices, start=1):
        d_apex = float(d[apex_idx])
        sector = int(g["sector"].iloc[apex_idx])

        prev_mid = 0.5 * (d[selected_indices[zone_num - 2]] + d_apex) if zone_num > 1 else 0.0
        next_mid = (
            0.5 * (d_apex + d[selected_indices[zone_num]])
            if zone_num < len(selected_indices)
            else ref_total
        )
        d_entry = max(prev_mid, d_apex - 220.0)
        d_exit = min(next_mid, d_apex + 160.0)

        entry_mask = (d >= d_entry) & (d <= d_apex)
        apex_mask = (d >= max(d_entry, d_apex - 45.0)) & (d <= min(d_exit, d_apex + 45.0))
        exit_mask = (d >= d_apex) & (d <= d_exit)

        entry_idx = int(np.searchsorted(d, d_entry))
        exit_idx = min(len(d) - 1, int(np.searchsorted(d, d_exit)))

        entry_a = float(g.loc[entry_mask, "speed_a"].max())
        entry_b = float(g.loc[entry_mask, "speed_b"].max())
        apex_a = float(g.loc[apex_mask, "speed_a"].min())
        apex_b = float(g.loc[apex_mask, "speed_b"].min())
        exit_a = float(g["speed_a"].iloc[exit_idx])
        exit_b = float(g["speed_b"].iloc[exit_idx])

        brk_a_d = g.loc[entry_mask & (g["brake_a"] > 0), "distance_m"]
        brk_b_d = g.loc[entry_mask & (g["brake_b"] > 0), "distance_m"]
        brake_pt_a = float(brk_a_d.iloc[0]) if not brk_a_d.empty else None
        brake_pt_b = float(brk_b_d.iloc[0]) if not brk_b_d.empty else None
        brake_diff_m = (
            round(brake_pt_b - brake_pt_a, 1)
            if (brake_pt_a is not None and brake_pt_b is not None)
            else None
        )

        thr_a_d = g.loc[exit_mask & (g["throttle_a"] >= 95.0), "distance_m"]
        thr_b_d = g.loc[exit_mask & (g["throttle_b"] >= 95.0), "distance_m"]
        thr_pt_a = float(thr_a_d.iloc[0]) if not thr_a_d.empty else None
        thr_pt_b = float(thr_b_d.iloc[0]) if not thr_b_d.empty else None
        thr_diff_m = (
            round(thr_pt_b - thr_pt_a, 1)
            if (thr_pt_a is not None and thr_pt_b is not None)
            else None
        )

        zone_delta_s = float(g["delta_s"].iloc[exit_idx] - g["delta_s"].iloc[entry_idx])

        zone_type = (
            "Heavy Braking"
            if (brake_pt_a is not None and brake_pt_b is not None and (entry_a - apex_a) >= 75)
            else ("Braking Zone" if (brake_pt_a is not None or brake_pt_b is not None) else "Lift / Fast Corner")
        )

        row_dict: dict[str, Any] = {
            "Zone": f"Z{zone_num}",
            "Label": f"Z{zone_num} (~{int(round(d_apex))}m · S{sector})",
            "Sector": f"S{sector}",
            "Est. Apex Dist (m)": round(d_apex, 0),
            "Type": zone_type,
            f"{comparison.driver_a} Entry (km/h)": round(entry_a, 1),
            f"{comparison.driver_b} Entry (km/h)": round(entry_b, 1),
            f"{comparison.driver_a} Apex (km/h)": round(apex_a, 1),
            f"{comparison.driver_b} Apex (km/h)": round(apex_b, 1),
            "Est. Apex Δ (B-A km/h)": round(apex_b - apex_a, 1),
            f"{comparison.driver_a} Exit (km/h)": round(exit_a, 1),
            f"{comparison.driver_b} Exit (km/h)": round(exit_b, 1),
            "Est. Brake Pt Δ (B-A m)": brake_diff_m,
            "Est. Throttle-On Δ (B-A m)": thr_diff_m,
            "Est. Zone Δt (B-A s)": round(zone_delta_s, 3),
            "Zone Advantage": (
                comparison.driver_b
                if zone_delta_s < -0.015
                else (comparison.driver_a if zone_delta_s > 0.015 else "Within Noise")
            ),
        }
        if comparison.has_track_coords:
            row_dict["x"] = float(g["x"].iloc[apex_idx])
            row_dict["y"] = float(g["y"].iloc[apex_idx])
        rows.append(row_dict)

    return pd.DataFrame(rows)


def generate_engineering_insights(
    comparison: AlignedComparison,
    metrics_a: dict[str, Any],
    metrics_b: dict[str, Any],
    corners_df: pd.DataFrame,
    season_year: int | None = None,
) -> list[dict[str, str]]:
    """Produce disciplined engineering observations separated from setup/technique hypotheses."""
    insights: list[dict[str, str]] = []
    driver_a = comparison.driver_a
    driver_b = comparison.driver_b
    lap_a = float(metrics_a["Lap Time (s)"])
    lap_b = float(metrics_b["Lap Time (s)"])
    gap = lap_b - lap_a  # negative => B faster
    uncert = compute_sampling_uncertainty(comparison)

    if abs(gap) < 0.001:
        winner = "Tie"
        loser = "Tie"
        abs_gap = 0.0
    elif gap < 0:
        winner, loser = driver_b, driver_a
        abs_gap = abs(gap)
    else:
        winner, loser = driver_a, driver_b
        abs_gap = abs(gap)

    # 1. Direct FIA Sector Breakdown (observed official timing)
    sector_deltas = {}
    for s in (1, 2, 3):
        sa = metrics_a.get(f"Sector {s} (s)")
        sb = metrics_b.get(f"Sector {s} (s)")
        if sa is not None and sb is not None:
            sector_deltas[f"Sector {s}"] = sb - sa

    if sector_deltas and winner != "Tie":
        win_sign = -1 if winner == driver_b else 1
        won_sectors = [k for k, v in sector_deltas.items() if v * win_sign > 0.001]
        decisive_sec = max(sector_deltas.items(), key=lambda kv: kv[1] * win_sign)
        sec_summary = ", ".join(f"{k}: {format_delta(v)}" for k, v in sector_deltas.items())

        headline = (
            f"Official FIA timing: {winner} led all three sectors ({abs_gap:.3f}s total)"
            if len(won_sectors) == 3
            else f"Official FIA timing: {winner} built the {abs_gap:.3f}s margin primarily in {decisive_sec[0]}"
        )
        insights.append(
            {
                "category": "Observed FIA Timing",
                "title": headline,
                "detail": (
                    f"Direct timing shows the largest sector margin in **{decisive_sec[0]}** "
                    f"({abs(decisive_sec[1]):.3f}s, {abs(decisive_sec[1]) / max(abs_gap, 1e-6) * 100:.0f}% of the lap gap). "
                    f"Official sector deltas ({driver_b} − {driver_a}): {sec_summary}."
                ),
            }
        )

    # 2. Estimated Corner-Zone Gains (derived with explicit uncertainty)
    if not corners_df.empty and winner != "Tie":
        win_sign = -1 if winner == driver_b else 1
        scored = corners_df.copy()
        scored["_win_gain"] = scored["Est. Zone Δt (B-A s)"] * win_sign
        top_wins = scored.sort_values("_win_gain", ascending=False).head(2)
        top_loss = scored.sort_values("_win_gain", ascending=True).head(1)

        parts = []
        for _, r in top_wins.iterrows():
            if r["_win_gain"] > 0.020:
                apex_d = r["Est. Apex Δ (B-A km/h)"] * (-win_sign)
                brk_d = r["Est. Brake Pt Δ (B-A m)"]
                cues = []
                if abs(apex_d) >= 1.5:
                    cues.append(f"{apex_d:+.1f} km/h est. apex speed")
                # Only cite brake point delta when it exceeds the ~3.7 Hz spatial uncertainty bound
                if pd.notna(brk_d) and abs(brk_d) >= uncert["brake_point_delta_uncert_m"]:
                    later = (brk_d > 0 and winner == driver_b) or (brk_d < 0 and winner == driver_a)
                    cues.append(f"~{abs(brk_d):.0f}m {'later' if later else 'earlier'} brake flag")
                cue_txt = f" ({', '.join(cues)})" if cues else ""
                parts.append(f"**{r['Label']}**: ~{r['_win_gain']:.3f}s estimated gain{cue_txt}")

        counter_txt = ""
        if not top_loss.empty and top_loss.iloc[0]["_win_gain"] < -0.025:
            lr = top_loss.iloc[0]
            counter_txt = f" Conversely, {loser} showed an estimated ~{abs(lr['_win_gain']):.3f}s gain through **{lr['Label']}**."

        if parts:
            insights.append(
                {
                    "category": "Derived Corner Estimates",
                    "title": f"Largest estimated corner-zone gains for {winner}",
                    "detail": (
                        "; ".join(parts)
                        + "."
                        + counter_txt
                        + f" (Telemetry-derived estimates at ~{uncert['approx_hz']:.1f} Hz; "
                        f"braking-point differences carry ±{uncert['brake_point_delta_uncert_m']:.0f}m spatial discretization uncertainty.)"
                    ),
                }
            )

    # 3. Straight-Line vs. Cornering Speed Profile (Observation separated from Hypothesis)
    st_a = metrics_a.get("Speed Trap (km/h)") or metrics_a["Peak Speed (km/h)"]
    st_b = metrics_b.get("Speed Trap (km/h)") or metrics_b["Peak Speed (km/h)"]
    st_source = "official speed trap" if (metrics_a.get("Speed Trap (km/h)") and metrics_b.get("Speed Trap (km/h)")) else "telemetry peak speed"
    peak_diff = float(st_b) - float(st_a)
    apex_mean_diff = float(corners_df["Est. Apex Δ (B-A km/h)"].mean()) if not corners_df.empty else 0.0

    if abs(peak_diff) >= 2.0 or abs(apex_mean_diff) >= 1.5:
        straight_leader = driver_b if peak_diff > 0 else driver_a
        corner_leader = driver_b if apex_mean_diff > 0 else driver_a
        if straight_leader != corner_leader and abs(peak_diff) >= 2.0 and abs(apex_mean_diff) >= 1.5:
            title = "Observed straight-line vs. cornering speed divergence"
            detail = (
                f"**Observed:** {straight_leader} recorded +{abs(peak_diff):.1f} km/h higher {st_source} "
                f"({driver_a}: {st_a:.0f} vs. {driver_b}: {st_b:.0f} km/h), while {corner_leader} averaged "
                f"+{abs(apex_mean_diff):.1f} km/h higher estimated apex speed across detected corners. "
                f"**Possible hypotheses:** this pattern is consistent with a downforce/drag setup trade-off, "
                f"slipstream/wind variance, ERS deployment differences, or corner-entry technique—none of which "
                f"can be isolated uniquely from public car telemetry."
            )
        else:
            dom = straight_leader if abs(peak_diff) >= abs(apex_mean_diff) else corner_leader
            title = f"Observed speed profile advantage for {dom}"
            detail = (
                f"**Observed:** {st_source.capitalize()} {driver_a} {st_a:.0f} km/h vs. {driver_b} {st_b:.0f} km/h "
                f"({peak_diff:+.1f} km/h); mean estimated corner apex speed delta ({driver_b} − {driver_a}): "
                f"{apex_mean_diff:+.1f} km/h. **Possible hypotheses:** stronger exit traction, lower drag/higher "
                f"power deployment, or cleaner slipstream/track evolution on the faster run."
            )
        insights.append(
            {
                "category": "Speed Profile & Hypotheses",
                "title": title,
                "detail": detail,
            }
        )

    # 4. Observed Control Inputs (Throttle / Brake / Coasting / DRS or 2026 Active Aero)
    ft_diff = metrics_b["Full Throttle (%)"] - metrics_a["Full Throttle (%)"]
    brk_time_diff = metrics_b["Est. Braking Time (s)"] - metrics_a["Est. Braking Time (s)"]
    coast_diff = metrics_b["Coasting (%)"] - metrics_a["Coasting (%)"]
    drs_a_val = metrics_a.get("DRS Active (%)")
    drs_b_val = metrics_b.get("DRS Active (%)")
    if drs_a_val is not None and drs_b_val is not None:
        aero_txt = f" DRS active: {driver_a} {drs_a_val:.1f}% vs. {driver_b} {drs_b_val:.1f}%."
    elif season_year is not None and season_year >= 2026:
        aero_txt = " 2026 Active Aero deployment is not populated in OpenF1 telemetry (marked unavailable)."
    else:
        aero_txt = " DRS channel unavailable for one or both drivers."

    insights.append(
        {
            "category": "Observed Control Inputs",
            "title": "Throttle, braking, and coasting duty cycle",
            "detail": (
                f"**{driver_a}:** {metrics_a['Full Throttle (%)']:.1f}% full throttle, "
                f"~{metrics_a['Est. Braking Time (s)']:.2f}s braking ({metrics_a['Braking (%)']:.1f}%), "
                f"{metrics_a['Coasting (%)']:.1f}% coasting. "
                f"**{driver_b}:** {metrics_b['Full Throttle (%)']:.1f}% full throttle ({ft_diff:+.1f}%), "
                f"~{metrics_b['Est. Braking Time (s)']:.2f}s braking ({brk_time_diff:+.2f}s), "
                f"{metrics_b['Coasting (%)']:.1f}% coasting ({coast_diff:+.1f}%).{aero_txt} "
                f"Note: brake is a binary 0/100 switch, so trail-braking pressure modulation is unobserved."
            ),
        }
    )

    # 5. Tyre Context & Alignment Diagnostics
    comp_a, comp_b = metrics_a["Compound"], metrics_b["Compound"]
    age_a, age_b = metrics_a["Tyre Age (laps)"], metrics_b["Tyre Age (laps)"]
    unavailable_set = {"UNKNOWN", "UNAVAILABLE"}
    if comp_a in unavailable_set and comp_b in unavailable_set:
        tyre_note = "Tyre stint metadata unavailable for this dataset."
    elif comp_a != comp_b:
        tyre_note = f"Different tyre compounds compared: {driver_a} on **{comp_a}** vs. {driver_b} on **{comp_b}**."
    elif age_a is not None and age_b is not None and abs(age_a - age_b) >= 2:
        tyre_note = (
            f"Both on **{comp_a}**, with different tyre age ({driver_a}: {age_a} laps vs. {driver_b}: {age_b} laps)."
        )
    else:
        age_txt = f" (age {age_a} vs. {age_b} laps)" if (age_a is not None and age_b is not None) else ""
        tyre_note = f"Matched **{comp_a}** compound{age_txt}."

    drift_note = (
        f" Estimated wheel-speed integrated lap distance ({comparison.ref_total_distance_m:.1f}m, distinct from official "
        f"homologated circuit length) differed by {comparison.raw_distance_drift_m:+.1f}m "
        f"({comparison.raw_distance_drift_pct:+.2f}%) prior to {comparison.alignment_mode.lower()}."
    )
    insights.append(
        {
            "category": "Context & Alignment Diagnostics",
            "title": "Tyre parity, estimated distance, and integration drift",
            "detail": (tyre_note + drift_note).strip(),
        }
    )

    return insights
