"""Formula 1 Telemetry & Performance Engineering Analyzer.

Interactive motorsport engineering dashboard powered by OpenF1 telemetry data
with exact boundary & sector-loop interpolation, piecewise FIA sector-anchored
estimated-distance alignment, telemetry quality validation, corner/braking-zone
decomposition, and track dominance visualization.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from f1_telemetry.alignment import align_driver_pair, prepare_lap_telemetry
from f1_telemetry.api import (
    SUPPORTED_SEASONS,
    SUPPORTED_SESSION_TYPES,
    OpenF1Client,
    OpenF1Error,
    RaceControlStatus,
    filter_selectable_laps,
)
from f1_telemetry.charts import (
    build_circuit_map,
    build_corner_breakdown_chart,
    build_delta_chart,
    build_input_distribution_chart,
    build_mini_sector_strip,
    build_sector_delta_chart,
    build_telemetry_stack,
)
from f1_telemetry.colors import COMPOUND_COLORS, resolve_driver_pair_colors
from f1_telemetry.metrics import (
    compute_driver_metrics,
    compute_sampling_uncertainty,
    detect_corners_and_braking_zones,
    format_delta,
    format_lap_time,
    generate_engineering_insights,
    get_season_regulation_note,
)
from f1_telemetry.sample_data import has_offline_sample, load_offline_bahrain_sample

# ---------------------------------------------------------------------------
# Page Configuration & Motorsport Engineering Styling (Accessible & Responsive)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="F1 Telemetry Analyzer · Race Engineering Console",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1480px;
    }
    .f1-header-bar {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.9rem;
        padding: 0.9rem 1.25rem;
        background: #121721;
        border: 1px solid #1F2735;
        border-left: 4px solid #E10600;
        border-radius: 6px;
        margin-bottom: 1.0rem;
    }
    .f1-title {
        font-size: 1.35rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #F0F6FC;
        margin: 0;
    }
    .f1-subtitle {
        font-size: 0.86rem;
        color: #9EAAB8;
        margin-top: 0.15rem;
    }
    .f1-pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .f1-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #D0D7DE;
        background: #0B0E14;
        border: 1px solid #2A3649;
        padding: 0.28rem 0.6rem;
        border-radius: 4px;
    }
    .driver-card {
        background: #121721;
        border: 1px solid #1F2735;
        border-radius: 6px;
        padding: 0.95rem 1.15rem;
        height: 100%;
    }
    .driver-card-top {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .driver-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F0F6FC;
    }
    .driver-team {
        font-size: 0.8rem;
        color: #9EAAB8;
        margin-top: 0.1rem;
    }
    .lap-time-display {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.65rem;
        font-weight: 700;
        color: #F0F6FC;
        margin-top: 0.45rem;
        letter-spacing: -0.02em;
    }
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.5rem;
        align-items: center;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #B0BAC6;
    }
    .tyre-badge {
        display: inline-block;
        padding: 0.12rem 0.45rem;
        border-radius: 3px;
        font-weight: 700;
        font-size: 0.7rem;
        letter-spacing: 0.04em;
    }
    .insight-card {
        background: #121721;
        border: 1px solid #1F2735;
        border-radius: 6px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
    }
    .insight-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #79C0FF;
        margin-bottom: 0.25rem;
    }
    .insight-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #F0F6FC;
        margin-bottom: 0.25rem;
    }
    .insight-body {
        font-size: 0.86rem;
        color: #D0D7DE;
        line-height: 1.5;
    }
    .section-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #9EAAB8;
        margin-bottom: 0.35rem;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 600;
        font-size: 0.88rem;
        padding-top: 0.6rem;
        padding-bottom: 0.6rem;
    }
    div[data-testid="stTabs"] button[role="tab"]:focus-visible {
        outline: 2px solid #79C0FF;
        outline-offset: 2px;
    }
    @media (max-width: 900px) {
        .f1-header-bar {
            flex-direction: column;
            align-items: flex-start;
        }
        .f1-title {
            font-size: 1.15rem;
        }
        .lap-time-display {
            font-size: 1.35rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Access Helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def _get_client() -> OpenF1Client:
    return OpenF1Client()


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_sessions(year: int, session_name: str) -> pd.DataFrame:
    return _get_client().get_sessions(year, session_name)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_drivers(session_key: int) -> pd.DataFrame:
    return _get_client().get_drivers(session_key)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_race_control_status(session_key: int) -> RaceControlStatus:
    return _get_client().get_race_control_status(session_key)


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_driver_laps(session_key: int, driver_number: int) -> pd.DataFrame:
    rc_status = _cached_race_control_status(session_key)
    return _get_client().get_driver_laps(
        session_key,
        driver_number,
        deleted_laps=rc_status.deleted_laps,
        race_control_confirmed=rc_status.available,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_lap_bundle(
    session_key: int,
    driver_number: int,
    lap_start_iso: str,
    lap_duration: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = _get_client()
    ts = pd.to_datetime(lap_start_iso, utc=True)
    tel = client.get_lap_telemetry(session_key, driver_number, ts, lap_duration)
    loc = client.get_lap_location(session_key, driver_number, ts, lap_duration)
    return tel, loc


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_weather(session_key: int, target_iso: str | None) -> dict[str, Any]:
    ts = pd.to_datetime(target_iso, utc=True) if target_iso else None
    return _get_client().get_session_weather(session_key, target_time=ts)


def _select_lap_option(
    laps_df: pd.DataFrame,
    include_deleted: bool,
    sidebar_label: str,
    key: str,
) -> tuple[pd.Series | None, int]:
    """Render a sidebar lap picker that strictly enforces include_deleted=False."""
    eligible, excluded_deleted = filter_selectable_laps(laps_df, include_deleted=include_deleted)
    if eligible.empty:
        return None, excluded_deleted

    fastest_idx = eligible["lap_duration"].idxmin()
    fastest_lap_num = int(eligible.loc[fastest_idx, "lap_number"])
    lap_choices = ["Fastest Valid Lap"] + [int(x) for x in eligible["lap_number"].tolist()]

    def _fmt_lap(opt: Any) -> str:
        if opt == "Fastest Valid Lap":
            row = eligible.loc[fastest_idx]
            tag = " [DELETED]" if row["is_deleted"] else ""
            return f"Fastest (L{fastest_lap_num} · {format_lap_time(row['lap_duration'])}{tag})"
        row = eligible[eligible["lap_number"] == opt].iloc[0]
        tag = " [DELETED]" if row["is_deleted"] else ""
        comp = str(row.get("compound", ""))
        comp_txt = f" · {comp[:1]}" if comp and comp not in ("UNKNOWN", "UNAVAILABLE") else ""
        return f"Lap {opt} · {format_lap_time(row['lap_duration'])}{comp_txt}{tag}"

    picked = st.sidebar.selectbox(sidebar_label, lap_choices, format_func=_fmt_lap, key=key)
    if picked == "Fastest Valid Lap":
        return eligible.loc[fastest_idx], excluded_deleted
    return eligible[eligible["lap_number"] == picked].iloc[0], excluded_deleted


def _render_driver_card(
    driver_meta: dict[str, Any],
    metrics: dict[str, Any],
    accent_color: str,
    gap_text: str,
    gap_color: str,
    is_deleted: bool,
) -> None:
    comp = metrics["Compound"]
    bg_c, fg_c = COMPOUND_COLORS.get(comp, COMPOUND_COLORS["UNAVAILABLE"])
    age = metrics["Tyre Age (laps)"]
    age_txt = f" · {age}L" if age is not None else ""
    deleted_badge = (
        '<span class="tyre-badge" style="background:#8B1E2B;color:#FFF;">DELETED</span>'
        if is_deleted
        else ""
    )
    s1_txt = f"S1 {metrics['Sector 1 (s)']:.3f}" if metrics.get("Sector 1 (s)") is not None else "S1 —"
    s2_txt = f"S2 {metrics['Sector 2 (s)']:.3f}" if metrics.get("Sector 2 (s)") is not None else "S2 —"
    s3_txt = f"S3 {metrics['Sector 3 (s)']:.3f}" if metrics.get("Sector 3 (s)") is not None else "S3 —"

    card_html = (
        f'<div class="driver-card" role="region" aria-label="{html.escape(driver_meta["driver_name"])} lap summary" '
        f'style="border-left: 4px solid {accent_color};">'
        f'<div class="driver-card-top">'
        f'<div>'
        f'<div class="driver-name">{html.escape(driver_meta["driver_name"])} '
        f'<span style="color:#9EAAB8;font-family:\'JetBrains Mono\',monospace;font-size:0.82rem;">'
        f'#{driver_meta["driver_number"]} · {html.escape(driver_meta["name_acronym"])}</span></div>'
        f'<div class="driver-team">{html.escape(driver_meta["team_name"])}</div>'
        f'</div>'
        f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:0.95rem;font-weight:700;color:{gap_color};">'
        f'{html.escape(gap_text)}</div>'
        f'</div>'
        f'<div class="lap-time-display">{metrics["Lap Time"]}</div>'
        f'<div class="meta-row">'
        f'<span>LAP {metrics["Lap #"]}</span>'
        f'<span class="tyre-badge" style="background:{bg_c};color:{fg_c};">{html.escape(comp)}{age_txt}</span>'
        f'{deleted_badge}'
        f'<span>{s1_txt}</span><span>{s2_txt}</span><span>{s3_txt}</span>'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
st.sidebar.markdown("### Session & Telemetry Controls")

source_options = ["Live OpenF1 API (2023–2026)"]
if has_offline_sample():
    source_options.append("Offline Sample · 2025 Bahrain Q3")

data_source = st.sidebar.radio("Data Source", source_options, index=0)

use_offline = data_source != "Live OpenF1 API (2023–2026)"
fallback_notice: str | None = None

session_meta: dict[str, Any] = {}
driver_a_meta: dict[str, Any] = {}
driver_b_meta: dict[str, Any] = {}
lap_a: pd.Series | None = None
lap_b: pd.Series | None = None
laps_a_all = pd.DataFrame()
laps_b_all = pd.DataFrame()
raw_tel_a = pd.DataFrame()
raw_tel_b = pd.DataFrame()
raw_loc_a = pd.DataFrame()
raw_loc_b = pd.DataFrame()
weather: dict[str, Any] = {}
rc_status = RaceControlStatus(available=False, status_note="Race Control status not yet loaded.")

if not use_offline:
    year = st.sidebar.selectbox("Season", SUPPORTED_SEASONS, index=SUPPORTED_SEASONS.index(2025))
    session_name = st.sidebar.selectbox("Session", SUPPORTED_SESSION_TYPES, index=0)

    try:
        with st.spinner("Loading FIA session calendar from OpenF1..."):
            sessions_df = _cached_sessions(year, session_name)
    except OpenF1Error as exc:
        if has_offline_sample():
            use_offline = True
            fallback_notice = (
                f"OpenF1 API could not be reached ({exc}). "
                "Loaded the bundled 2025 Bahrain GP Qualifying dataset so you can explore the analyzer offline."
            )
        else:
            st.error(f"Unable to reach OpenF1 API: {exc}")
            st.stop()

if not use_offline:
    if sessions_df.empty:
        st.warning(f"No completed {session_name} sessions found for {year}.")
        st.stop()

    session_map = {int(r["session_key"]): r["session_label"] for _, r in sessions_df.iterrows()}
    session_keys = list(session_map.keys())
    default_idx = session_keys.index(10010) if 10010 in session_keys else 0

    session_key = st.sidebar.selectbox(
        "Grand Prix",
        session_keys,
        index=default_idx,
        format_func=lambda k: session_map[k],
    )
    sess_row = sessions_df[sessions_df["session_key"] == session_key].iloc[0]

    try:
        with st.spinner("Loading driver roster..."):
            drivers_df = _cached_drivers(session_key)
    except OpenF1Error as exc:
        st.error(f"Could not retrieve drivers for this session: {exc}")
        st.stop()

    if len(drivers_df) < 2:
        st.warning("Fewer than two drivers available in this session.")
        st.stop()

    driver_records = {r["driver_name"]: r.to_dict() for _, r in drivers_df.iterrows()}
    driver_names = list(driver_records.keys())

    idx_a = driver_names.index("Lando Norris") if "Lando Norris" in driver_names else 0
    idx_b = driver_names.index("Oscar Piastri") if "Oscar Piastri" in driver_names else (1 if idx_a == 0 else 0)

    driver_a_name = st.sidebar.selectbox("Driver 1 (Reference)", driver_names, index=idx_a)
    driver_b_name = st.sidebar.selectbox("Driver 2 (Comparison)", driver_names, index=idx_b)

    if driver_a_name == driver_b_name:
        st.warning("Select two different drivers to run a comparative telemetry analysis.")
        st.stop()

    driver_a_meta = driver_records[driver_a_name]
    driver_b_meta = driver_records[driver_b_name]

    include_deleted = st.sidebar.checkbox(
        "Allow FIA track-limits deleted laps",
        value=False,
        help="When unchecked, laps deleted by FIA Race Control are strictly excluded and will never be selected.",
    )

    try:
        with st.spinner("Retrieving timing sheets, tyre stints, and FIA Race Control..."):
            rc_status = _cached_race_control_status(session_key)
            laps_a_all = _cached_driver_laps(session_key, int(driver_a_meta["driver_number"]))
            laps_b_all = _cached_driver_laps(session_key, int(driver_b_meta["driver_number"]))
    except OpenF1Error as exc:
        st.error(f"Could not retrieve lap data: {exc}")
        st.stop()

    lap_a, del_excl_a = _select_lap_option(
        laps_a_all,
        include_deleted,
        f"{driver_a_meta['name_acronym']} Lap",
        f"lap_a_{session_key}_{driver_a_meta['driver_number']}_{include_deleted}",
    )
    lap_b, del_excl_b = _select_lap_option(
        laps_b_all,
        include_deleted,
        f"{driver_b_meta['name_acronym']} Lap",
        f"lap_b_{session_key}_{driver_b_meta['driver_number']}_{include_deleted}",
    )

    if lap_a is None or lap_b is None:
        missing_msgs = []
        if lap_a is None:
            if del_excl_a > 0:
                missing_msgs.append(
                    f"{driver_a_name} has no valid non-deleted timed laps ({del_excl_a} timed lap(s) deleted by FIA Race Control)."
                )
            else:
                missing_msgs.append(f"{driver_a_name} has no complete non-pit-out timed laps in this session.")
        if lap_b is None:
            if del_excl_b > 0:
                missing_msgs.append(
                    f"{driver_b_name} has no valid non-deleted timed laps ({del_excl_b} timed lap(s) deleted by FIA Race Control)."
                )
            else:
                missing_msgs.append(f"{driver_b_name} has no complete non-pit-out timed laps in this session.")
        st.warning(
            " ".join(missing_msgs)
            + (" Enable 'Allow FIA track-limits deleted laps' in the sidebar if you wish to inspect deleted laps." if (del_excl_a > 0 or del_excl_b > 0) else "")
        )
        st.stop()

    try:
        with st.spinner("Downloading windowed car telemetry & track coordinates..."):
            raw_tel_a, raw_loc_a = _cached_lap_bundle(
                session_key,
                int(driver_a_meta["driver_number"]),
                str(lap_a["date_start"]),
                float(lap_a["lap_duration"]),
            )
            raw_tel_b, raw_loc_b = _cached_lap_bundle(
                session_key,
                int(driver_b_meta["driver_number"]),
                str(lap_b["date_start"]),
                float(lap_b["lap_duration"]),
            )
            weather = _cached_weather(session_key, str(lap_a["date_start"]))
    except OpenF1Error as exc:
        st.error(f"Unable to download telemetry for the selected laps: {exc}")
        st.stop()

    session_meta = {
        "year": year,
        "session_name": session_name,
        "session_label": session_map[session_key],
        "circuit": str(sess_row.get("circuit_short_name") or sess_row.get("country_name") or "Circuit"),
        "source_badge": "LIVE OPENF1 API",
    }

else:
    sample = load_offline_bahrain_sample()
    driver_a_name = "Lando Norris"
    driver_b_name = "Oscar Piastri"
    driver_a_meta = sample["drivers_meta"][driver_a_name]
    driver_b_meta = sample["drivers_meta"][driver_b_name]
    laps_df = sample["laps"]
    laps_a_all = laps_df[laps_df["driver_name"] == driver_a_name].copy()
    laps_b_all = laps_df[laps_df["driver_name"] == driver_b_name].copy()
    lap_a = laps_a_all.iloc[0]
    lap_b = laps_b_all.iloc[0]
    raw_tel_a = sample["telemetry"][sample["telemetry"]["driver_name"] == driver_a_name].copy()
    raw_tel_b = sample["telemetry"][sample["telemetry"]["driver_name"] == driver_b_name].copy()
    raw_loc_a = sample["track"][sample["track"]["driver_name"] == driver_a_name].copy()
    raw_loc_b = sample["track"][sample["track"]["driver_name"] == driver_b_name].copy()
    weather = sample["weather"]
    rc_status = sample["race_control_status"]
    session_meta = {
        "year": sample["year"],
        "session_name": sample["session_name"],
        "session_label": sample["session_label"],
        "circuit": sample["circuit"],
        "source_badge": "OFFLINE SAMPLE (DOCUMENTED)" if sample["metadata_documented"] else "OFFLINE CSV ONLY",
    }

# Alignment engineering toggle
st.sidebar.divider()
st.sidebar.markdown("### Engineering Settings")
alignment_choice = st.sidebar.radio(
    "Distance Alignment Method",
    ["Sector-Anchored (FIA Loops)", "Raw Speed Integration"],
    index=0,
    help=(
        "Sector-Anchored inserts exact FIA Start, S1, S2, and Finish nodes before distance integration "
        "and aligns each sector piecewise. Raw Speed Integration shows unanchored wheel-speed integration drift."
    ),
)
sector_anchored = alignment_choice == "Sector-Anchored (FIA Loops)"

# ---------------------------------------------------------------------------
# Run Core Telemetry Validation, Alignment, Metrics, Corner Detection & Brief
# ---------------------------------------------------------------------------
try:
    prep_a = prepare_lap_telemetry(raw_tel_a, lap_a, driver_a_meta["driver_name"])
    prep_b = prepare_lap_telemetry(raw_tel_b, lap_b, driver_b_meta["driver_name"])
    comparison = align_driver_pair(
        prep_a,
        lap_a,
        prep_b,
        lap_b,
        loc_a=raw_loc_a,
        loc_b=raw_loc_b,
        sector_anchored=sector_anchored,
    )
    metrics_a = compute_driver_metrics(prep_a, lap_a)
    metrics_b = compute_driver_metrics(prep_b, lap_b)
    corners_df = detect_corners_and_braking_zones(comparison)
    insights = generate_engineering_insights(
        comparison,
        metrics_a,
        metrics_b,
        corners_df,
        season_year=session_meta["year"],
    )
    uncert = compute_sampling_uncertainty(comparison)
except Exception as exc:
    st.error(f"Telemetry validation/processing rejected this comparison: {exc}")
    st.stop()

colors = resolve_driver_pair_colors(
    driver_a_meta["driver_name"],
    driver_a_meta.get("team_colour"),
    driver_a_meta.get("team_name"),
    driver_b_meta["driver_name"],
    driver_b_meta.get("team_colour"),
    driver_b_meta.get("team_name"),
)

# ---------------------------------------------------------------------------
# Header Banner, Quality/Validity Notices & Driver Comparison Cards
# ---------------------------------------------------------------------------
if fallback_notice:
    st.warning(fallback_notice)

if not rc_status.available:
    st.warning(f"Lap Validity Notice: {rc_status.status_note}")

weather_pills = [f'<span class="f1-pill">{html.escape(session_meta["source_badge"])}</span>']
if weather.get("track_temp_c") is not None:
    weather_pills.append(f'<span class="f1-pill">TRACK {weather["track_temp_c"]:.1f}°C</span>')
if weather.get("air_temp_c") is not None:
    weather_pills.append(f'<span class="f1-pill">AIR {weather["air_temp_c"]:.1f}°C</span>')
if weather.get("wind_speed_ms") is not None:
    weather_pills.append(f'<span class="f1-pill">WIND {weather["wind_speed_ms"]:.1f} m/s</span>')
if weather.get("rainfall"):
    weather_pills.append('<span class="f1-pill" style="color:#00D2FF;border-color:#00D2FF;">WET TRACK</span>')
if not weather:
    weather_pills.append('<span class="f1-pill">WEATHER UNAVAILABLE</span>')

header_html = (
    f'<div class="f1-header-bar" role="banner" aria-label="Session header">'
    f'<div>'
    f'<div class="f1-title">F1 Telemetry &amp; Performance Engineering Analyzer</div>'
    f'<div class="f1-subtitle">{session_meta["year"]} · {html.escape(session_meta["session_label"])} · '
    f'{html.escape(session_meta["session_name"])}</div>'
    f'</div>'
    f'<div class="f1-pill-row">{"".join(weather_pills)}</div>'
    f'</div>'
)
st.markdown(header_html, unsafe_allow_html=True)

lap_time_a = float(metrics_a["Lap Time (s)"])
lap_time_b = float(metrics_b["Lap Time (s)"])
gap_b_minus_a = lap_time_b - lap_time_a

card_col1, card_col2 = st.columns(2)
with card_col1:
    gap_a_txt = (
        "FASTER REF"
        if gap_b_minus_a > 0.0005
        else (f"+{abs(gap_b_minus_a):.3f}s" if gap_b_minus_a < -0.0005 else "TIE")
    )
    gap_a_col = "#2ED573" if gap_b_minus_a > 0.0005 else "#FF6B6B"
    _render_driver_card(
        driver_a_meta,
        metrics_a,
        colors[driver_a_meta["driver_name"]],
        gap_a_txt,
        gap_a_col,
        bool(lap_a.get("is_deleted", False)),
    )

with card_col2:
    gap_b_txt = f"{gap_b_minus_a:+.3f}s" if abs(gap_b_minus_a) >= 0.0005 else "TIE"
    gap_b_col = "#2ED573" if gap_b_minus_a < -0.0005 else "#FF6B6B"
    _render_driver_card(
        driver_b_meta,
        metrics_b,
        colors[driver_b_meta["driver_name"]],
        gap_b_txt,
        gap_b_col,
        bool(lap_b.get("is_deleted", False)),
    )

# Surface telemetry data quality / regulation notices cleanly
if comparison.quality_warnings:
    with st.expander(f"Telemetry Quality & Channel Notices ({len(comparison.quality_warnings)})", expanded=False):
        for w in comparison.quality_warnings:
            st.markdown(f"- {w}")
        if session_meta["year"] >= 2026:
            st.info(get_season_regulation_note(session_meta["year"]))

st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Engineering Workspace Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_telemetry, tab_delta, tab_map, tab_laps = st.tabs(
    [
        "Overview & Engineering Brief",
        "Telemetry Traces",
        "Lap Delta & Corner Analysis",
        "Circuit Map",
        "Session Laps & Methodology",
    ]
)

da_name = driver_a_meta["driver_name"]
db_name = driver_b_meta["driver_name"]

# ===========================================================================
# TAB 1: OVERVIEW & ENGINEERING BRIEF
# ===========================================================================
with tab_overview:
    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="section-tag">Automated Race Engineering Brief (Observations vs. Hypotheses)</div>', unsafe_allow_html=True)
        for item in insights:
            detail_safe = html.escape(item["detail"])
            parts = detail_safe.split("**")
            formatted_detail = "".join(
                f"<strong style='color:#F0F6FC;'>{p}</strong>" if idx % 2 == 1 else p
                for idx, p in enumerate(parts)
            )
            insight_html = (
                f'<div class="insight-card" role="region" aria-label="{html.escape(item["category"])}">'
                f'<div class="insight-tag">{html.escape(item["category"])}</div>'
                f'<div class="insight-title">{html.escape(item["title"])}</div>'
                f'<div class="insight-body">{formatted_detail}</div>'
                f'</div>'
            )
            st.markdown(insight_html, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-tag">Official FIA Sectors &amp; Estimated Input Duty Cycle</div>', unsafe_allow_html=True)
        st.plotly_chart(build_sector_delta_chart(comparison, colors), width="stretch", theme=None)
        st.plotly_chart(build_input_distribution_chart(metrics_a, metrics_b), width="stretch", theme=None)

    mini_fig = build_mini_sector_strip(comparison)
    if mini_fig is not None:
        st.plotly_chart(mini_fig, width="stretch", theme=None)

    st.markdown('<div class="section-tag">Direct FIA Timing vs. Derived Telemetry Estimates</div>', unsafe_allow_html=True)

    direct_keys = [
        ("Lap Time", "Direct (FIA / OpenF1)"),
        ("Sector 1 (s)", "Direct (FIA / OpenF1)"),
        ("Sector 2 (s)", "Direct (FIA / OpenF1)"),
        ("Sector 3 (s)", "Direct (FIA / OpenF1)"),
        ("Speed Trap (km/h)", "Direct (FIA / OpenF1)"),
        ("I1 Speed (km/h)", "Direct (FIA / OpenF1)"),
        ("I2 Speed (km/h)", "Direct (FIA / OpenF1)"),
        ("Compound", "Direct (OpenF1 Stints)"),
        ("Tyre Age (laps)", "Direct (OpenF1 Stints)"),
    ]
    drs_source_label = (
        "Unavailable (2026 Active Aero)"
        if (session_meta["year"] >= 2026 and metrics_a.get("DRS Active (%)") is None and metrics_b.get("DRS Active (%)") is None)
        else "Derived (Car Telemetry)"
    )
    derived_keys = [
        ("Peak Speed (km/h)", "Derived (Car Telemetry)"),
        ("Min Speed (km/h)", "Derived (Car Telemetry)"),
        ("Est. Mean Speed (km/h)", "Derived (Time-Weighted)"),
        ("Full Throttle (%)", "Derived (Car Telemetry)"),
        ("Partial Throttle (%)", "Derived (Car Telemetry)"),
        ("Coasting (%)", "Derived (Car Telemetry)"),
        ("Braking (%)", "Derived (Car Telemetry)"),
        ("Est. Braking Time (s)", "Derived (Car Telemetry)"),
        ("DRS Active (%)", drs_source_label),
        ("Gear Shifts", "Derived (Car Telemetry)"),
        ("Gear 8 (%)", "Derived (Car Telemetry)"),
        ("Max RPM", "Derived (Car Telemetry)"),
        ("Est. Peak Braking (g)", "Derived (Smoothed dv/dt)"),
        ("Est. Peak Accel (g)", "Derived (Smoothed dv/dt)"),
        ("Est. Integrated Dist (m)", "Derived (∫v dt, ≠ official length)"),
        ("Max Sampling Gap (s)", "Telemetry QC Diagnostic"),
    ]

    summary_rows = []
    for key, provenance in direct_keys + derived_keys:
        va = metrics_a.get(key)
        vb = metrics_b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va is not None and vb is not None:
            diff_val = vb - va
            delta_str = f"{diff_val:+.3f}" if "(s)" in key else f"{diff_val:+.2f}"
        else:
            delta_str = "—"

        def _fmt_val(v: Any, k: str) -> str:
            if v is None:
                return "Unavailable" if k == "DRS Active (%)" else "—"
            return str(v)

        summary_rows.append(
            {
                "Metric": key,
                "Source / Provenance": provenance,
                da_name: _fmt_val(va, key),
                db_name: _fmt_val(vb, key),
                f"Δ ({driver_b_meta['name_acronym']} − {driver_a_meta['name_acronym']})": delta_str,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, hide_index=True, width="stretch", height=500)

    st.download_button(
        "Export Performance Metrics (CSV)",
        data=summary_df.to_csv(index=False),
        file_name=f"f1_metrics_{session_meta['year']}_{driver_a_meta['name_acronym']}_vs_{driver_b_meta['name_acronym']}.csv",
        mime="text/csv",
    )

# ===========================================================================
# TAB 2: TELEMETRY TRACES
# ===========================================================================
with tab_telemetry:
    ctrl1, ctrl2, ctrl3 = st.columns([1.4, 2.2, 0.9])
    with ctrl1:
        x_mode = st.radio(
            "Horizontal Axis",
            ["Distance (m)", "Lap Progress (%)", "Elapsed Time (s)"],
            horizontal=True,
        )
    with ctrl2:
        channel_labels = {
            "delta": "Lap Delta",
            "speed": "Speed",
            "speed_delta": "Speed Δ",
            "throttle": "Throttle",
            "brake": "Brake",
            "gear": "Gear",
            "rpm": "RPM",
            "drs": "DRS / Active Aero" if session_meta["year"] >= 2026 else "DRS",
        }
        default_channels = ["delta", "speed", "throttle", "brake", "gear"]
        if comparison.drs_available_a or comparison.drs_available_b:
            default_channels.append("drs")
        selected_channels = st.multiselect(
            "Active Telemetry Channels",
            list(channel_labels.keys()),
            default=default_channels,
            format_func=lambda c: channel_labels[c],
        )
    with ctrl3:
        show_corner_pins = st.checkbox("Corner Zone Pins", value=True)

    tel_fig = build_telemetry_stack(
        comparison,
        colors,
        channels=selected_channels,
        x_mode=x_mode,
        corners_df=corners_df,
        show_corner_markers=show_corner_pins,
        season_year=session_meta["year"],
    )
    st.plotly_chart(tel_fig, width="stretch", theme=None)

    bracket_note = (
        "Exact bracketing samples used at Start & Finish."
        if (prep_a.has_start_bracket and prep_a.has_end_bracket and prep_b.has_start_bracket and prep_b.has_end_bracket)
        else "Unbracketed lap boundary extrapolated from nearest in-lap sample."
    )
    st.caption(
        f"Alignment: {comparison.alignment_mode} · Estimated wheel-speed track length: {comparison.ref_total_distance_m:.1f} m "
        f"(telemetry-derived ∫v dt, distinct from official FIA homologated circuit length) · "
        f"Raw integration drift: {comparison.raw_distance_drift_m:+.1f} m ({comparison.raw_distance_drift_pct:+.2f}%) · "
        f"Median sampling interval: ~{uncert['median_dt_ms']:.0f} ms (~{uncert['approx_hz']:.1f} Hz). {bracket_note}"
    )

# ===========================================================================
# TAB 3: LAP DELTA & CORNER ANALYSIS
# ===========================================================================
with tab_delta:
    st.plotly_chart(build_delta_chart(comparison, colors, corners_df=corners_df), width="stretch", theme=None)

    # Checkpoint verification strip — ALWAYS displays actual calculated curve values & FIA residuals
    cp_start = comparison.checkpoints["start"]
    cp_s1 = comparison.checkpoints.get("s1")
    cp_s2 = comparison.checkpoints.get("s2")
    cp_fin = comparison.checkpoints["finish"]

    def _cp_sub(cp: Any) -> str:
        if cp is None:
            return "Unavailable"
        fia_txt = format_delta(cp.fia_delta_s) if cp.fia_delta_s is not None else "N/A"
        err_txt = f"{cp.error_ms:+.1f} ms" if cp.error_ms is not None else "N/A"
        return f"FIA {fia_txt} ({err_txt})"

    mode_short = "Anchored" if comparison.sector_anchored else "Unanchored"
    vc1, vc2, vc3, vc4 = st.columns(4)
    vc1.metric(
        "Start (0 m)",
        format_delta(cp_start.curve_delta_s),
        f"FIA 0.000s ({cp_start.error_ms:+.1f} ms)",
    )
    vc2.metric(
        f"S1 Delta ({mode_short})",
        format_delta(cp_s1.curve_delta_s) if cp_s1 else "—",
        _cp_sub(cp_s1),
    )
    vc3.metric(
        f"S1+S2 Delta ({mode_short})",
        format_delta(cp_s2.curve_delta_s) if cp_s2 else "—",
        _cp_sub(cp_s2),
    )
    vc4.metric(
        "Finish Delta",
        format_delta(cp_fin.curve_delta_s),
        _cp_sub(cp_fin),
    )

    if not comparison.sector_anchored:
        st.info(
            "Raw Speed Integration mode is active: sector timing loops are NOT anchored, so S1 and S2 residuals "
            "show actual cumulative wheel-speed / line-length integration drift relative to official FIA sector times."
        )

    st.divider()
    st.markdown('<div class="section-tag">Detected Braking Zones &amp; Corner Estimates</div>', unsafe_allow_html=True)
    st.caption(
        f"Chronological corner zones (Z1, Z2, ...) are detected automatically from shared speed minima—not unverified "
        f"official turn numbers. At ~{uncert['approx_hz']:.1f} Hz (~{uncert['median_dt_ms']:.0f} ms spacing, "
        f"~{uncert['step_at_300kmh_m']:.1f} m per packet at 300 km/h), paired braking-point deltas carry "
        f"±{uncert['brake_point_delta_uncert_m']:.0f} m discretization uncertainty and apex positions ±{uncert['apex_pos_uncert_m']:.0f} m."
    )

    if corners_df.empty:
        st.info("No distinct corner speed minima met the prominence threshold for this lap.")
    else:
        st.plotly_chart(
            build_corner_breakdown_chart(corners_df, da_name, db_name, colors),
            width="stretch",
            theme=None,
        )

        display_cols = [c for c in corners_df.columns if c not in ("x", "y", "Label")]
        st.dataframe(corners_df[display_cols], hide_index=True, width="stretch")

        st.download_button(
            "Export Corner Estimates (CSV)",
            data=corners_df[display_cols].to_csv(index=False),
            file_name=f"f1_corners_{session_meta['year']}_{driver_a_meta['name_acronym']}_vs_{driver_b_meta['name_acronym']}.csv",
            mime="text/csv",
        )

# ===========================================================================
# TAB 4: CIRCUIT MAP
# ===========================================================================
with tab_map:
    mc1, mc2, mc3, mc4 = st.columns([1.8, 1.1, 1.1, 0.8])
    with mc1:
        map_mode = st.selectbox(
            "Track Overlay Mode",
            [
                "Time Gain / Loss (Dominance)",
                "Speed Delta (Driver 2 − Driver 1)",
                "Single-Driver Channel",
            ],
        )
    with mc2:
        single_driver = st.selectbox(
            "Driver (Single-Driver Mode)",
            [da_name, db_name],
            disabled=(map_mode != "Single-Driver Channel"),
        )
    with mc3:
        single_channel = st.selectbox(
            "Channel Overlay",
            ["Speed (km/h)", "Throttle (%)", "Braking Zones", "Gear", "DRS Active"],
            disabled=(map_mode != "Single-Driver Channel"),
        )
    with mc4:
        show_map_corners = st.checkbox("Corner Labels", value=True, key="map_corners")

    map_fig = build_circuit_map(
        comparison,
        colors,
        circuit_name=session_meta["circuit"],
        map_mode=map_mode,
        single_driver=single_driver,
        single_channel=single_channel,
        corners_df=corners_df,
        show_corners=show_map_corners,
        season_year=session_meta["year"],
    )
    st.plotly_chart(map_fig, width="stretch", theme=None)

    st.caption(
        "Time Gain / Loss Dominance colors each track segment by the local spatial derivative of the estimated delta curve "
        "(dΔt/ds, smoothed over ~75 m to suppress ~3.7 Hz sampling jitter). Diamonds mark Start/Finish (S/F) and Sector lines (S1, S2)."
    )

# ===========================================================================
# TAB 5: SESSION LAPS & METHODOLOGY
# ===========================================================================
with tab_laps:
    st.markdown('<div class="section-tag">Full Session Lap Sheets (Including Deleted &amp; Pit-Out Laps)</div>', unsafe_allow_html=True)
    st.caption(f"Race Control Verification: {rc_status.status_note}")

    lc1, lc2 = st.columns(2)
    for col, dmeta, ldf in [(lc1, driver_a_meta, laps_a_all), (lc2, driver_b_meta, laps_b_all)]:
        with col:
            st.markdown(f"**{dmeta['driver_name']}** ({dmeta['team_name']})")
            if ldf.empty:
                st.info("No lap table available.")
            else:
                view = ldf.copy()
                view["Lap"] = view["lap_number"].apply(lambda x: str(int(x)) if pd.notna(x) else "—")
                view["Time"] = view["lap_duration"].apply(format_lap_time)
                view["S1"] = view["duration_sector_1"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
                view["S2"] = view["duration_sector_2"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
                view["S3"] = view["duration_sector_3"].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "—")
                view["Tyre"] = view.get("compound", "UNAVAILABLE").fillna("UNAVAILABLE")
                view["Age"] = view["tyre_age"].apply(lambda x: f"{int(x)}L" if pd.notna(x) else "—")
                view["Trap"] = view["st_speed"].apply(lambda x: f"{int(x)}" if pd.notna(x) else "—")
                view["Status"] = [
                    "DELETED" if d else ("Pit Out" if p else ("Valid" if v else "Incomplete"))
                    for d, p, v in zip(
                        view.get("is_deleted", False),
                        view.get("is_pit_out_lap", False),
                        view.get("is_valid_timed", False),
                    )
                ]
                cols = ["Lap", "Time", "S1", "S2", "S3", "Tyre", "Age", "Trap", "Status"]
                st.dataframe(view[cols], hide_index=True, width="stretch", height=320)

    st.divider()
    st.markdown('<div class="section-tag">Engineering Methodology, Regulations &amp; Limitations</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        **1. Data Provenance (Direct Measurements vs. Derived Estimates)**
        - **Directly Retrieved (OpenF1 / FIA Timing):** Official lap duration, Sector 1/2/3 times, speed traps (`I1`, `I2`, `ST`), FIA mini-sector codes (`2048`/`2049`/`2051`), Pirelli tyre stints (`/v1/stints`), track weather (`/v1/weather`), and FIA Race Control messages (`/v1/race_control`).
        - **Derived Telemetry Estimates:** Wheel-speed integrated distance ($s = \\int v\\,dt$, distinct from official FIA homologated circuit length), sector-anchored alignment, continuous lap-time delta $\\Delta t(s)$, local gain rate $d\\Delta t / ds$, time-weighted mean speed, input duty cycle, smoothed longitudinal $g$, and chronological corner-zone estimates.

        **2. Exact Boundary & Sector-Loop Insertion**
        - OpenF1 `car_data` arrives asynchronously at ~3.7 Hz (~240–270 ms spacing). This analyzer fetches a **±2.5 s buffer** and inserts exact interpolated nodes at `t = 0.000 s`, `t = t_S1`, `t = t_S1 + t_S2`, and `t = lap_duration` **prior to** trapezoidal integration.
        - In **Sector-Anchored** mode, each driver's distance is mapped piecewise onto the shared mean sector distances across physical FIA timing loops so the delta curve matches official FIA timing at Start, S1, S2, and Finish. Switching to **Raw Speed Integration** disables sector anchoring and reveals actual unanchored integration drift.

        **3. Season-Specific Regulation Note ({session_meta['year']})**
        - {get_season_regulation_note(session_meta['year'])}

        **4. Known Physical & Telemetry Uncertainties**
        - **Sampling Rate (~{uncert['approx_hz']:.1f} Hz):** At 300 km/h, each packet spans ~{uncert['step_at_300kmh_m']:.1f} m; paired braking-point deltas carry ±{uncert['brake_point_delta_uncert_m']:.0f} m discretization uncertainty and peak braking $g$ estimates carry ~±0.3 g uncertainty compared to 100–500 Hz ECU logs.
        - **Binary Brake Switch:** OpenF1 exposes `brake` as `0`/`100` rather than analog hydraulic pressure (bar), so trail-braking pressure decay is unobserved.
        - **Observations vs. Hypotheses:** Public car telemetry does not expose aero load, fuel load, slipstream strength, or ERS deployment schedules; setup/technique commentary is strictly framed as engineering hypotheses consistent with observed traces.
        """
    )
