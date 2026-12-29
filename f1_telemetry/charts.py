"""Professional motorsport Plotly figure builders for F1 Telemetry Analyzer."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from f1_telemetry.alignment import DRS_ACTIVE_CODES, AlignedComparison
from f1_telemetry.colors import MINI_SECTOR_COLORS
from f1_telemetry.metrics import format_delta

BG_COLOR = "#0B0E14"
PLOT_BG = "#10151F"
GRID_COLOR = "#1E2634"
AXIS_LINE = "#2C374A"
TEXT_COLOR = "#E6EDF3"
MUTED_TEXT = "#9EAAB8"  # WCAG AA/AAA contrast (>7:1) on dark slate
SECTOR_LINE_COLOR = "#4A566B"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"
MONO_FONT = "JetBrains Mono, Consolas, monospace"


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(0, 191, 255, {alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def _base_layout(title: str = "", height: int = 460) -> dict[str, Any]:
    return dict(
        title=dict(
            text=title,
            font=dict(size=15, color=TEXT_COLOR, family=FONT_FAMILY),
            x=0.01,
            xanchor="left",
        )
        if title
        else None,
        paper_bgcolor=BG_COLOR,
        plot_bgcolor=PLOT_BG,
        font=dict(color=TEXT_COLOR, family=FONT_FAMILY, size=12),
        height=height,
        margin=dict(l=64, r=24, t=64 if title else 36, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(16, 21, 31, 0.85)",
            bordercolor=AXIS_LINE,
            borderwidth=1,
            font=dict(size=11),
        ),
    )


def _add_sector_lines(
    fig: go.Figure,
    comparison: AlignedComparison,
    x_mode: str,
    rows: list[int] | None = None,
) -> None:
    """Overlay vertical S1 / S2 sector lines on estimated distance or progress plots."""
    if x_mode == "Elapsed Time (s)":
        return
    if comparison.ref_s1_distance_m is None or comparison.ref_s2_distance_m is None:
        return

    if x_mode == "Lap Progress (%)":
        s1_x = (comparison.ref_s1_distance_m / comparison.ref_total_distance_m) * 100.0
        s2_x = (comparison.ref_s2_distance_m / comparison.ref_total_distance_m) * 100.0
    else:
        s1_x = comparison.ref_s1_distance_m
        s2_x = comparison.ref_s2_distance_m

    suffix = "" if comparison.sector_anchored else " (est.)"
    for x_val, label in [(s1_x, f"S1{suffix}"), (s2_x, f"S2{suffix}")]:
        if rows is None:
            fig.add_vline(
                x=x_val,
                line_width=1,
                line_dash="dot",
                line_color=SECTOR_LINE_COLOR,
                annotation_text=label,
                annotation_position="top right",
                annotation_font=dict(color=MUTED_TEXT, size=11, family=MONO_FONT),
            )
        else:
            for idx, r in enumerate(rows):
                vline_kwargs: dict[str, Any] = dict(
                    x=x_val,
                    line_width=1,
                    line_dash="dot",
                    line_color=SECTOR_LINE_COLOR,
                    row=r,
                    col=1,
                )
                if idx == 0:
                    vline_kwargs.update(
                        annotation_text=label,
                        annotation_position="top right",
                        annotation_font=dict(color=MUTED_TEXT, size=10, family=MONO_FONT),
                    )
                fig.add_vline(**vline_kwargs)


def _encode_drs_series(arr: np.ndarray) -> np.ndarray:
    """Map OpenF1 DRS integers to 1.0 (ON), 0.0 (OFF), preserving missing values as NaN."""
    out = np.full(len(arr), np.nan, dtype=float)
    valid = ~np.isnan(arr)
    if np.any(valid):
        codes = np.rint(arr[valid]).astype(int)
        out[valid] = np.isin(codes, list(DRS_ACTIVE_CODES)).astype(float)
    return out


def build_telemetry_stack(
    comparison: AlignedComparison,
    colors: dict[str, str],
    channels: list[str],
    x_mode: str = "Distance (m)",
    corners_df: pd.DataFrame | None = None,
    show_corner_markers: bool = True,
    season_year: int | None = None,
) -> go.Figure:
    """Build synchronized multi-channel telemetry stack for Driver A vs Driver B."""
    drs_title = "DRS / Active Aero" if (season_year is not None and season_year >= 2026) else "DRS"
    channel_meta = {
        "delta": ("Lap Delta (s)", "linear"),
        "speed": ("Speed (km/h)", "linear"),
        "speed_delta": ("Speed Δ (km/h)", "linear"),
        "throttle": ("Throttle (%)", "linear"),
        "brake": ("Brake", "hv"),
        "gear": ("Gear", "hv"),
        "rpm": ("Engine RPM", "linear"),
        "drs": (drs_title, "hv"),
    }

    active = [c for c in channels if c in channel_meta]
    if not active:
        active = ["speed", "throttle", "brake", "gear"]

    n_rows = len(active)
    row_heights = [1.45 if c == "speed" else (1.1 if c == "delta" else 0.72) for c in active]
    total_h = sum(row_heights)
    row_heights = [h / total_h for h in row_heights]

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.025,
        row_heights=row_heights,
        subplot_titles=[channel_meta[c][0] for c in active],
    )

    da = comparison.driver_a
    db = comparison.driver_b
    ca = colors[da]
    cb = colors[db]
    g = comparison.grid

    if x_mode == "Distance (m)":
        x_grid = g["distance_m"]
        x_a = comparison.prep_a.telemetry["distance_m"]
        x_b = comparison.prep_b.telemetry["distance_m"]
        x_title = f"Estimated Track Distance (m) · {comparison.alignment_mode}"
    elif x_mode == "Lap Progress (%)":
        x_grid = g["lap_progress_pct"]
        x_a = comparison.prep_a.telemetry["lap_progress_pct"]
        x_b = comparison.prep_b.telemetry["lap_progress_pct"]
        x_title = f"Estimated Lap Progress (%) · {comparison.alignment_mode}"
    else:
        x_grid = g["time_a_s"]
        x_a = comparison.prep_a.telemetry["elapsed_time"]
        x_b = comparison.prep_b.telemetry["elapsed_time"]
        x_title = "Elapsed Lap Time (s)"

    legend_shown = False

    for row_idx, ch in enumerate(active, start=1):
        label, shape = channel_meta[ch]
        xref_dom = f"x{row_idx} domain" if row_idx > 1 else "x domain"
        yref_dom = f"y{row_idx} domain" if row_idx > 1 else "y domain"

        if ch == "delta":
            if x_mode == "Elapsed Time (s)":
                fig.add_annotation(
                    text="Switch horizontal axis to Distance (m) or Lap Progress (%) to view aligned Lap Delta",
                    xref=xref_dom,
                    yref=yref_dom,
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(color=MUTED_TEXT, size=12),
                )
            else:
                y_d = g["delta_s"].to_numpy()
                fig.add_trace(
                    go.Scatter(
                        x=x_grid,
                        y=np.where(y_d >= 0, y_d, 0.0),
                        mode="lines",
                        line=dict(width=0),
                        fill="tozeroy",
                        fillcolor=_hex_to_rgba(ca, 0.22),
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=row_idx,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_grid,
                        y=np.where(y_d <= 0, y_d, 0.0),
                        mode="lines",
                        line=dict(width=0),
                        fill="tozeroy",
                        fillcolor=_hex_to_rgba(cb, 0.22),
                        hoverinfo="skip",
                        showlegend=False,
                    ),
                    row=row_idx,
                    col=1,
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_grid,
                        y=y_d,
                        name=f"Δt ({db} − {da})",
                        line=dict(color="#E6EDF3", width=2.0),
                        hovertemplate="%{y:+.3f} s<extra>Est. Delta (B−A)</extra>",
                        showlegend=False,
                    ),
                    row=row_idx,
                    col=1,
                )
                fig.add_hline(y=0, line_dash="dash", line_color="#5B677C", line_width=1, row=row_idx, col=1)

        elif ch == "speed_delta":
            y_sd = g["speed_delta_kmh"].to_numpy()
            fig.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_sd,
                    name=f"Speed Δ ({db} − {da})",
                    line=dict(color="#7EE787", width=1.8),
                    fill="tozeroy",
                    fillcolor="rgba(126, 231, 135, 0.12)",
                    hovertemplate="%{y:+.1f} km/h<extra>Speed Δ (B−A)</extra>",
                    showlegend=False,
                ),
                row=row_idx,
                col=1,
            )
            fig.add_hline(y=0, line_dash="dash", line_color="#5B677C", line_width=1, row=row_idx, col=1)

        elif ch == "drs" and (not comparison.drs_available_a) and (not comparison.drs_available_b):
            msg = (
                "2026 Active Aerodynamics replaced legacy DRS; aero mode channel is not populated in OpenF1"
                if (season_year is not None and season_year >= 2026)
                else "DRS channel unavailable in source telemetry (not fabricated as zero)"
            )
            fig.add_annotation(
                text=msg,
                xref=xref_dom,
                yref=yref_dom,
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(color=MUTED_TEXT, size=11),
            )

        else:
            col_map = {
                "speed": ("speed", ".1f", " km/h"),
                "throttle": ("throttle", ".0f", "%"),
                "brake": ("brake", ".0f", ""),
                "gear": ("n_gear", ".0f", ""),
                "rpm": ("rpm", ",.0f", " rpm"),
                "drs": ("drs", ".0f", ""),
            }
            src_col, fmt, unit = col_map[ch]

            ya = comparison.prep_a.telemetry[src_col].to_numpy(dtype=float)
            yb = comparison.prep_b.telemetry[src_col].to_numpy(dtype=float)
            if ch == "brake":
                ya = (ya > 0).astype(int)
                yb = (yb > 0).astype(int)
            elif ch == "drs":
                ya = _encode_drs_series(ya)
                yb = _encode_drs_series(yb)

            show_leg = not legend_shown
            if ch != "drs" or comparison.drs_available_a:
                fig.add_trace(
                    go.Scatter(
                        x=x_a,
                        y=ya,
                        name=da,
                        legendgroup=da,
                        line=dict(color=ca, width=2.1, shape=shape),
                        connectgaps=False,
                        hovertemplate=f"%{{y:{fmt}}}{unit}<extra>{da}</extra>",
                        showlegend=show_leg,
                    ),
                    row=row_idx,
                    col=1,
                )
            if ch != "drs" or comparison.drs_available_b:
                fig.add_trace(
                    go.Scatter(
                        x=x_b,
                        y=yb,
                        name=db,
                        legendgroup=db,
                        line=dict(color=cb, width=2.1, shape=shape),
                        connectgaps=False,
                        hovertemplate=f"%{{y:{fmt}}}{unit}<extra>{db}</extra>",
                        showlegend=show_leg,
                    ),
                    row=row_idx,
                    col=1,
                )
            if ch != "drs":
                legend_shown = True

        yaxis_kwargs: dict[str, Any] = dict(
            title_text=label,
            title_font=dict(size=11, color=MUTED_TEXT),
            gridcolor=GRID_COLOR,
            zeroline=False,
            linecolor=AXIS_LINE,
            tickfont=dict(family=MONO_FONT, size=10, color=MUTED_TEXT),
        )
        if ch in ("brake", "drs"):
            yaxis_kwargs.update(tickvals=[0, 1], ticktext=["OFF", "ON"], range=[-0.15, 1.2])
        elif ch == "throttle":
            yaxis_kwargs.update(range=[-5, 108])
        elif ch == "gear":
            yaxis_kwargs.update(tickvals=[1, 2, 3, 4, 5, 6, 7, 8], range=[0.5, 8.6])

        fig.update_yaxes(**yaxis_kwargs, row=row_idx, col=1)
        fig.update_xaxes(
            gridcolor=GRID_COLOR,
            linecolor=AXIS_LINE,
            tickfont=dict(family=MONO_FONT, size=10, color=MUTED_TEXT),
            row=row_idx,
            col=1,
        )

    _add_sector_lines(fig, comparison, x_mode, rows=list(range(1, n_rows + 1)))

    if (
        show_corner_markers
        and corners_df is not None
        and not corners_df.empty
        and "speed" in active
        and x_mode != "Elapsed Time (s)"
    ):
        speed_row = active.index("speed") + 1
        max_spd = float(max(g["speed_a"].max(), g["speed_b"].max()))
        for _, cr in corners_df.iterrows():
            cx = (
                (cr["Est. Apex Dist (m)"] / comparison.ref_total_distance_m) * 100.0
                if x_mode == "Lap Progress (%)"
                else cr["Est. Apex Dist (m)"]
            )
            fig.add_annotation(
                x=cx,
                y=max_spd + 10,
                text=cr["Zone"],
                showarrow=False,
                font=dict(size=9, color="#B0BAC6", family=MONO_FONT),
                bgcolor="rgba(16, 21, 31, 0.78)",
                bordercolor="#2C374A",
                borderwidth=1,
                borderpad=2,
                row=speed_row,
                col=1,
            )

    fig.update_xaxes(title_text=x_title, title_font=dict(size=12, color=MUTED_TEXT), row=n_rows, col=1)
    fig.update_annotations(font=dict(size=12, color=TEXT_COLOR, family=FONT_FAMILY))

    layout = _base_layout(height=max(560, 175 * n_rows + 80))
    layout["hovermode"] = "x unified"
    layout["hoverlabel"] = dict(bgcolor="#161D2A", bordercolor=AXIS_LINE, font=dict(family=MONO_FONT, size=11))
    fig.update_layout(**layout)
    return fig


def build_delta_chart(
    comparison: AlignedComparison,
    colors: dict[str, str],
    corners_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build cumulative Lap Time Delta curve with honest anchored/unanchored checkpoint markers."""
    g = comparison.grid
    da = comparison.driver_a
    db = comparison.driver_b
    ca = colors[da]
    cb = colors[db]

    x = g["distance_m"].to_numpy()
    y = g["delta_s"].to_numpy()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=x,
            y=np.where(y >= 0, y, 0.0),
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(ca, 0.25),
            name=f"{da} ahead (+)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=np.where(y <= 0, y, 0.0),
            mode="lines",
            line=dict(width=0),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(cb, 0.25),
            name=f"{db} ahead (−)",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            name=f"Est. Delta ({db} − {da})",
            line=dict(color="#F0F6FC", width=2.6),
            customdata=np.column_stack([g["speed_a"], g["speed_b"], g["speed_delta_kmh"]]),
            hovertemplate=(
                "<b>Est. Distance:</b> %{x:.0f} m<br>"
                "<b>Est. Delta (B−A):</b> %{y:+.3f} s<br>"
                f"<b>{da}:</b> %{{customdata[0]:.1f}} km/h<br>"
                f"<b>{db}:</b> %{{customdata[1]:.1f}} km/h (%{{customdata[2]:+.1f}})"
                "<extra></extra>"
            ),
        )
    )

    fig.add_hline(y=0, line_dash="dash", line_color="#6E7A8F", line_width=1.2)
    _add_sector_lines(fig, comparison, "Distance (m)")

    # Plot actual calculated checkpoint values from comparison.checkpoints
    cp_order = [k for k in ("s1", "s2", "finish") if k in comparison.checkpoints]
    cp_x, cp_y, cp_labels, cp_hover = [], [], [], []
    for key in cp_order:
        cp = comparison.checkpoints[key]
        short = "FIN" if key == "finish" else cp.name
        cp_x.append(cp.distance_m)
        cp_y.append(cp.curve_delta_s)
        if not comparison.sector_anchored and cp.error_ms is not None and abs(cp.error_ms) >= 0.5:
            cp_labels.append(f"{short}: {format_delta(cp.curve_delta_s)} ({cp.error_ms:+.0f}ms)")
        else:
            cp_labels.append(f"{short}: {format_delta(cp.curve_delta_s)}")

        fia_str = format_delta(cp.fia_delta_s) if cp.fia_delta_s is not None else "N/A"
        err_str = f"{cp.error_ms:+.1f} ms" if cp.error_ms is not None else "N/A"
        cp_hover.append(
            f"<b>{cp.name}</b> at ~{cp.distance_m:.0f} m<br>"
            f"Calculated Curve: {format_delta(cp.curve_delta_s)}<br>"
            f"Official FIA Timing: {fia_str}<br>"
            f"Residual (Curve − FIA): {err_str}"
        )

    pin_name = (
        "FIA Sector Checkpoints (Anchored)"
        if comparison.sector_anchored
        else "Estimated Sector Positions (Unanchored)"
    )
    fig.add_trace(
        go.Scatter(
            x=cp_x,
            y=cp_y,
            mode="markers+text",
            marker=dict(
                size=9,
                color="#FFFFFF" if comparison.sector_anchored else "#FFD318",
                line=dict(color="#0B0E14", width=2),
            ),
            text=cp_labels,
            textposition=["bottom center" if v < 0 else "top center" for v in cp_y],
            textfont=dict(family=MONO_FONT, size=10, color="#FFFFFF"),
            name=pin_name,
            hovertext=cp_hover,
            hoverinfo="text",
        )
    )

    if corners_df is not None and not corners_df.empty:
        y_min = float(np.min(y))
        y_max = float(np.max(y))
        pad = max(0.08, 0.18 * (y_max - y_min))
        for _, cr in corners_df.iterrows():
            fig.add_annotation(
                x=cr["Est. Apex Dist (m)"],
                y=y_min - pad * 0.85,
                text=cr["Zone"],
                showarrow=False,
                font=dict(size=9, color=MUTED_TEXT, family=MONO_FONT),
            )

    layout = _base_layout(
        title=(
            f"Estimated Cumulative Lap Time Delta ({db} − {da}) · {comparison.alignment_mode}"
            f"<br><sup style='color:{MUTED_TEXT};'>Negative = {db} ahead · Positive = {da} ahead</sup>"
        ),
        height=460,
    )
    layout["title"]["y"] = 0.97
    layout["title"]["yanchor"] = "top"
    layout["margin"] = dict(l=64, r=32, t=102, b=48)
    layout["legend"]["y"] = 1.02
    fig.update_layout(**layout)
    fig.update_xaxes(
        title_text="Estimated Track Distance (m)",
        gridcolor=GRID_COLOR,
        linecolor=AXIS_LINE,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED_TEXT),
    )
    fig.update_yaxes(
        title_text="Time Delta (s)",
        gridcolor=GRID_COLOR,
        linecolor=AXIS_LINE,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED_TEXT),
    )
    return fig


def build_sector_delta_chart(comparison: AlignedComparison, colors: dict[str, str]) -> go.Figure:
    """Build official FIA Sector Delta diverging bar chart (in milliseconds)."""
    da = comparison.driver_a
    db = comparison.driver_b
    ca = colors[da]
    cb = colors[db]

    sectors, deltas_ms, bar_colors, labels, hover_texts = [], [], [], [], []
    for s_idx, col in [(1, "duration_sector_1"), (2, "duration_sector_2"), (3, "duration_sector_3")]:
        va = comparison.lap_a.get(col)
        vb = comparison.lap_b.get(col)
        if pd.notna(va) and pd.notna(vb):
            d_s = float(vb) - float(va)
            d_ms = d_s * 1000.0
            sectors.append(f"Sector {s_idx}")
            deltas_ms.append(d_ms)
            bar_colors.append(cb if d_ms < 0 else ca)
            winner = db if d_ms < 0 else (da if d_ms > 0 else "Tie")
            labels.append(f"{d_s:+.3f}s")
            hover_texts.append(
                f"<b>Official FIA Sector {s_idx}</b><br>"
                f"{da}: {float(va):.3f}s<br>"
                f"{db}: {float(vb):.3f}s<br>"
                f"Delta (B−A): {d_s:+.3f}s ({winner} faster)"
            )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=sectors[::-1],
            x=deltas_ms[::-1],
            orientation="h",
            marker_color=bar_colors[::-1],
            text=labels[::-1],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(family=MONO_FONT, size=11, color="#0B0E14"),
            hovertext=hover_texts[::-1],
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line_color="#6E7A8F", line_width=1.5)

    max_abs = max([abs(v) for v in deltas_ms], default=50.0) * 1.25
    layout = _base_layout(
        title=f"Official FIA Sector Deltas ({db} − {da})",
        height=270,
    )
    layout["margin"] = dict(l=88, r=36, t=50, b=46)
    fig.update_layout(**layout)
    fig.update_xaxes(
        title_text="Sector Delta (ms)",
        range=[-max_abs, max_abs],
        gridcolor=GRID_COLOR,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED_TEXT),
    )
    fig.update_yaxes(
        gridcolor="rgba(0,0,0,0)",
        tickfont=dict(size=12, color=TEXT_COLOR),
    )
    return fig


def build_mini_sector_strip(comparison: AlignedComparison) -> go.Figure | None:
    """Visualize official FIA mini-sector colors (Purple/Green/Yellow) across S1-S3."""
    rows = []
    for driver_name, lap in [(comparison.driver_a, comparison.lap_a), (comparison.driver_b, comparison.lap_b)]:
        segs: list[int] = []
        s1_len = s2_len = 0
        for idx, col in enumerate(["segments_sector_1", "segments_sector_2", "segments_sector_3"], start=1):
            val = lap.get(col)
            if isinstance(val, list):
                cleaned = [int(x) for x in val if x is not None]
                segs.extend(cleaned)
                if idx == 1:
                    s1_len = len(cleaned)
                elif idx == 2:
                    s2_len = len(cleaned)
        if segs:
            rows.append((driver_name, segs, s1_len, s2_len))

    if not rows:
        return None

    fig = go.Figure()
    for driver_name, segs, _s1, _s2 in rows:
        n = len(segs)
        for i, code in enumerate(segs):
            color, meaning = MINI_SECTOR_COLORS.get(code, ("#3A4556", f"Code {code}"))
            fig.add_trace(
                go.Bar(
                    x=[1],
                    y=[driver_name],
                    orientation="h",
                    marker=dict(color=color, line=dict(color=BG_COLOR, width=1.5)),
                    hovertemplate=f"<b>{driver_name}</b> · Mini-sector {i + 1}/{n}<br>{meaning}<extra></extra>",
                    showlegend=False,
                )
            )

    for code in (2051, 2049, 2048):
        color, meaning = MINI_SECTOR_COLORS[code]
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=10, symbol="square", color=color),
                name=meaning,
            )
        )

    s1_cut = rows[0][2]
    s2_cut = rows[0][2] + rows[0][3]
    if s1_cut > 0:
        fig.add_vline(x=s1_cut, line_color="#FFFFFF", line_width=1.5, line_dash="dot")
    if s2_cut > s1_cut:
        fig.add_vline(x=s2_cut, line_color="#FFFFFF", line_width=1.5, line_dash="dot")

    layout = _base_layout(title="Official FIA Mini-Sector Strip (S1 | S2 | S3)", height=235)
    layout["barmode"] = "stack"
    layout["margin"] = dict(l=130, r=24, t=82, b=28)
    layout["legend"]["y"] = 1.08
    fig.update_layout(**layout)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(tickfont=dict(size=12, color=TEXT_COLOR))
    return fig


def build_input_distribution_chart(
    metrics_a: dict[str, Any],
    metrics_b: dict[str, Any],
) -> go.Figure:
    """Compare driving input duty cycle (Full Throttle / Partial / Coasting / Braking)."""
    drivers = [metrics_a["Driver"], metrics_b["Driver"]]
    categories = [
        ("Full Throttle (%)", "#2ED573"),
        ("Partial Throttle (%)", "#F4C430"),
        ("Coasting (%)", "#7B8798"),
        ("Braking (%)", "#FF4757"),
    ]
    fig = go.Figure()
    for cat, color in categories:
        vals = [metrics_a[cat], metrics_b[cat]]
        fig.add_trace(
            go.Bar(
                y=drivers,
                x=vals,
                name=cat.replace(" (%)", ""),
                orientation="h",
                marker_color=color,
                text=[f"{v:.1f}%" if v >= 6.0 else "" for v in vals],
                textposition="inside",
                textfont=dict(family=MONO_FONT, size=11, color="#0B0E14"),
                hovertemplate=f"<b>%{{y}}</b> · {cat}: %{{x:.1f}}%<extra></extra>",
            )
        )

    layout = _base_layout(title="Estimated Input Duty Cycle Breakdown (%)", height=265)
    layout["title"]["y"] = 0.96
    layout["title"]["yanchor"] = "top"
    layout["barmode"] = "stack"
    layout["margin"] = dict(l=130, r=24, t=96, b=42)
    layout["legend"]["y"] = 1.04
    fig.update_layout(**layout)
    fig.update_xaxes(range=[0, 100], title_text="Estimated Share of Lap Duration (%)", gridcolor=GRID_COLOR)
    fig.update_yaxes(tickfont=dict(size=12, color=TEXT_COLOR))
    return fig


def build_corner_breakdown_chart(
    corners_df: pd.DataFrame,
    driver_a: str,
    driver_b: str,
    colors: dict[str, str],
) -> go.Figure:
    """Build corner-by-corner estimated time gain/loss bar chart (ms)."""
    ca = colors[driver_a]
    cb = colors[driver_b]

    deltas_ms = corners_df["Est. Zone Δt (B-A s)"].to_numpy(dtype=float) * 1000.0
    bar_colors = [cb if v < 0 else ca for v in deltas_ms]

    hover = []
    for _, r in corners_df.iterrows():
        brk_val = r["Est. Brake Pt Δ (B-A m)"]
        brk_txt = f"{brk_val:+.1f} m (est.)" if pd.notna(brk_val) else "N/A"
        hover.append(
            f"<b>{r['Label']}</b> ({r['Type']})<br>"
            f"Est. Zone Δt (B−A): <b>{r['Est. Zone Δt (B-A s)']:+.3f}s</b><br>"
            f"Est. Apex Speed: {driver_a} {r[f'{driver_a} Apex (km/h)']:.1f} vs "
            f"{driver_b} {r[f'{driver_b} Apex (km/h)']:.1f} km/h ({r['Est. Apex Δ (B-A km/h)']:+.1f})<br>"
            f"Est. Brake Pt Δ (B−A): {brk_txt}"
        )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=corners_df["Label"],
            y=deltas_ms,
            marker_color=bar_colors,
            text=[f"{v:+.0f}ms" for v in deltas_ms],
            textposition="outside",
            textfont=dict(family=MONO_FONT, size=10, color=TEXT_COLOR),
            hovertext=hover,
            hoverinfo="text",
            showlegend=False,
        )
    )
    fig.add_hline(y=0, line_color="#6E7A8F", line_width=1.4)

    max_abs = max(float(np.max(np.abs(deltas_ms))), 30.0) * 1.36
    layout = _base_layout(
        title=(
            f"Estimated Corner-Zone Time Gain / Loss ({driver_b} − {driver_a})"
            f"<br><sup style='color:{MUTED_TEXT};'>Negative = {driver_b} gained · Positive = {driver_a} gained (chronological zones, not official turn numbers)</sup>"
        ),
        height=410,
    )
    layout["margin"] = dict(l=68, r=24, t=72, b=56)
    fig.update_layout(**layout)
    fig.update_xaxes(tickfont=dict(family=MONO_FONT, size=10, color=MUTED_TEXT))
    fig.update_yaxes(
        title_text="Est. Zone Δt (ms)",
        range=[-max_abs, max_abs],
        gridcolor=GRID_COLOR,
        tickfont=dict(family=MONO_FONT, size=11, color=MUTED_TEXT),
    )
    return fig


def build_circuit_map(
    comparison: AlignedComparison,
    colors: dict[str, str],
    circuit_name: str,
    map_mode: str = "Time Gain / Loss (Dominance)",
    single_driver: str | None = None,
    single_channel: str = "Speed (km/h)",
    corners_df: pd.DataFrame | None = None,
    show_corners: bool = True,
    season_year: int | None = None,
) -> go.Figure:
    """Render interactive 2D motorsport circuit map with dominance, speed delta, or channel overlay."""
    fig = go.Figure()
    if not comparison.has_track_coords:
        fig.add_annotation(
            text="Track coordinate telemetry (/v1/location) unavailable for this session.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=14, color=MUTED_TEXT),
        )
        fig.update_layout(**_base_layout(title=f"{circuit_name} · Circuit Map", height=580))
        return fig

    g = comparison.grid
    da = comparison.driver_a
    db = comparison.driver_b
    ca = colors[da]
    cb = colors[db]

    x = g["x"].to_numpy(dtype=float)
    y = g["y"].to_numpy(dtype=float)
    d = g["distance_m"].to_numpy(dtype=float)

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color="#202938", width=11),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    if map_mode == "Time Gain / Loss (Dominance)":
        rate = g["delta_rate_s_per_100m"].to_numpy(dtype=float)
        b_gaining = rate < 0

        xa_seg, ya_seg, ha_seg = [], [], []
        xb_seg, yb_seg, hb_seg = [], [], []

        for i in range(len(x) - 1):
            hover_txt = (
                f"<b>Est. Distance:</b> {d[i]:.0f} m (S{int(g['sector'].iloc[i])})<br>"
                f"<b>{da}:</b> {g['speed_a'].iloc[i]:.1f} km/h | <b>{db}:</b> {g['speed_b'].iloc[i]:.1f} km/h<br>"
                f"<b>Est. Cum. Delta (B−A):</b> {g['delta_s'].iloc[i]:+.3f} s<br>"
                f"<b>Est. Local Rate:</b> {rate[i]:+.3f} s/100m"
            )
            if b_gaining[i]:
                xb_seg.extend([x[i], x[i + 1], None])
                yb_seg.extend([y[i], y[i + 1], None])
                hb_seg.extend([hover_txt, hover_txt, ""])
            else:
                xa_seg.extend([x[i], x[i + 1], None])
                ya_seg.extend([y[i], y[i + 1], None])
                ha_seg.extend([hover_txt, hover_txt, ""])

        fig.add_trace(
            go.Scatter(
                x=xa_seg,
                y=ya_seg,
                mode="lines",
                name=f"{da} gaining (est.)",
                line=dict(color=ca, width=6),
                hovertext=ha_seg,
                hoverinfo="text",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=xb_seg,
                y=yb_seg,
                mode="lines",
                name=f"{db} gaining (est.)",
                line=dict(color=cb, width=6),
                hovertext=hb_seg,
                hoverinfo="text",
            )
        )
        title = f"{circuit_name} · Estimated Time Gain / Loss Dominance Map"

    elif map_mode == "Speed Delta (Driver 2 − Driver 1)":
        sd = g["speed_delta_kmh"].to_numpy(dtype=float)
        lim = max(12.0, float(np.percentile(np.abs(sd), 96)))
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                mode="markers",
                name="Speed Delta",
                marker=dict(
                    size=7,
                    color=sd,
                    colorscale=[[0.0, ca], [0.5, "#E6EDF3"], [1.0, cb]],
                    cmin=-lim,
                    cmax=lim,
                    showscale=True,
                    colorbar=dict(
                        title=dict(text="Speed Δ<br>(km/h)", font=dict(size=11)),
                        tickfont=dict(family=MONO_FONT, size=10),
                        thickness=14,
                    ),
                ),
                customdata=np.column_stack([d, g["speed_a"], g["speed_b"], sd, g["delta_s"]]),
                hovertemplate=(
                    "<b>Est. Distance:</b> %{customdata[0]:.0f} m<br>"
                    f"<b>{da}:</b> %{{customdata[1]:.1f}} km/h<br>"
                    f"<b>{db}:</b> %{{customdata[2]:.1f}} km/h<br>"
                    "<b>Speed Δ (B−A):</b> %{customdata[3]:+.1f} km/h<br>"
                    "<b>Est. Cum. Δt:</b> %{customdata[4]:+.3f} s"
                    "<extra></extra>"
                ),
                showlegend=False,
            )
        )
        title = f"{circuit_name} · Speed Delta Map ({db} − {da})"

    else:
        target_driver = single_driver or da
        suffix = "a" if target_driver == da else "b"
        ch_spec = {
            "Speed (km/h)": (f"speed_{suffix}", "Turbo", "Speed (km/h)", None, None),
            "Throttle (%)": (f"throttle_{suffix}", "YlGn", "Throttle (%)", 0, 100),
            "Braking Zones": (f"brake_{suffix}", [[0, "#2C374A"], [1, "#FF3B5C"]], "Brake", 0, 1),
            "Gear": (f"gear_{suffix}", "Viridis", "Gear", 1, 8),
            "DRS Active": (f"drs_{suffix}", [[0, "#2C374A"], [1, "#00F0FF"]], "DRS", 0, 1),
        }
        col_name, cscale, cbar_title, cmin, cmax = ch_spec.get(
            single_channel, (f"speed_{suffix}", "Turbo", "Speed (km/h)", None, None)
        )
        vals = g[col_name].to_numpy(dtype=float)

        if single_channel == "DRS Active" and np.isnan(vals).all():
            msg = (
                "2026 Active Aero deployment is not populated in OpenF1 telemetry."
                if (season_year is not None and season_year >= 2026)
                else f"DRS telemetry channel unavailable for {target_driver}."
            )
            fig.add_annotation(
                text=msg,
                x=0.5,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
                bgcolor="rgba(11, 14, 20, 0.88)",
                bordercolor=AXIS_LINE,
                borderwidth=1,
                borderpad=8,
                font=dict(size=12, color=MUTED_TEXT),
            )
            title = f"{circuit_name} · {target_driver} (DRS Unavailable)"
        else:
            valid_mask = ~np.isnan(vals)
            fig.add_trace(
                go.Scatter(
                    x=x[valid_mask],
                    y=y[valid_mask],
                    mode="markers",
                    name=target_driver,
                    marker=dict(
                        size=7,
                        color=vals[valid_mask],
                        colorscale=cscale,
                        cmin=cmin if cmin is not None else float(np.nanmin(vals)),
                        cmax=cmax if cmax is not None else float(np.nanmax(vals)),
                        showscale=True,
                        colorbar=dict(
                            title=dict(text=cbar_title, font=dict(size=11)),
                            tickfont=dict(family=MONO_FONT, size=10),
                            thickness=14,
                        ),
                    ),
                    customdata=np.column_stack(
                        [
                            d[valid_mask],
                            g[f"speed_{suffix}"].to_numpy()[valid_mask],
                            g[f"throttle_{suffix}"].to_numpy()[valid_mask],
                            g[f"gear_{suffix}"].to_numpy()[valid_mask],
                        ]
                    ),
                    hovertemplate=(
                        f"<b>{target_driver}</b> · ~%{{customdata[0]:.0f}} m<br>"
                        "Speed: %{customdata[1]:.1f} km/h<br>"
                        "Throttle: %{customdata[2]:.0f}% | Gear: %{customdata[3]:.0f}"
                        "<extra></extra>"
                    ),
                    showlegend=False,
                )
            )
            title = f"{circuit_name} · {target_driver} ({single_channel})"

    pins: list[tuple[float, float, str, str]] = [(x[0], y[0], "S/F", "#FFFFFF")]
    if comparison.ref_s1_distance_m is not None:
        i1 = int(np.argmin(np.abs(d - comparison.ref_s1_distance_m)))
        pins.append((x[i1], y[i1], "S1", "#FFD318"))
    if comparison.ref_s2_distance_m is not None:
        i2 = int(np.argmin(np.abs(d - comparison.ref_s2_distance_m)))
        pins.append((x[i2], y[i2], "S2", "#00D2FF"))

    for px, py, plabel, pcol in pins:
        fig.add_trace(
            go.Scatter(
                x=[px],
                y=[py],
                mode="markers+text",
                marker=dict(size=12, color=pcol, symbol="diamond", line=dict(color="#0B0E14", width=2)),
                text=[plabel],
                textposition="top center",
                textfont=dict(family=MONO_FONT, size=11, color=pcol),
                showlegend=False,
                hovertemplate=f"<b>{plabel} Timing Line</b><extra></extra>",
            )
        )

    if show_corners and corners_df is not None and not corners_df.empty and {"x", "y"}.issubset(corners_df.columns):
        fig.add_trace(
            go.Scatter(
                x=corners_df["x"],
                y=corners_df["y"],
                mode="markers+text",
                marker=dict(size=7, color="#121721", line=dict(color="#9EAAB8", width=1.5)),
                text=corners_df["Zone"],
                textposition="bottom center",
                textfont=dict(family=MONO_FONT, size=10, color="#D0D7DE"),
                name="Detected Corner Zones",
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Est. Zone Δt (B−A): %{customdata:+.3f} s<extra></extra>"
                ),
                customdata=corners_df["Est. Zone Δt (B-A s)"],
            )
        )

    layout = _base_layout(title=title, height=650)
    layout["title"]["y"] = 0.97
    layout["title"]["yanchor"] = "top"
    layout["margin"] = dict(l=20, r=20, t=96, b=20)
    layout["legend"]["y"] = 1.02
    fig.update_layout(**layout)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig
