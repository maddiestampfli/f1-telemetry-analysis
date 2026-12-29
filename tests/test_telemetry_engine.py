"""Automated unit & regression test suite for F1 Telemetry Analyzer."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from f1_telemetry.alignment import align_driver_pair, prepare_lap_telemetry
from f1_telemetry.api import (
    OpenF1Client,
    OpenF1Error,
    filter_selectable_laps,
    parse_deleted_laps,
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
from f1_telemetry.colors import (
    _color_distance,
    ensure_dark_bg_readable,
    resolve_driver_pair_colors,
)
from f1_telemetry.metrics import (
    compute_driver_metrics,
    compute_sampling_uncertainty,
    detect_corners_and_braking_zones,
    format_delta,
    format_lap_time,
    generate_engineering_insights,
    get_season_regulation_note,
)
from f1_telemetry.sample_data import DATA_DIR, load_offline_bahrain_sample


def _make_synthetic_lap(
    speed_fn,
    lap_duration: float,
    s1: float,
    s2: float,
    s3: float,
    dt_step: float = 0.25,
    t_offset: float = 0.13,
    include_brackets: bool = True,
    drs_missing: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    lap_start = pd.Timestamp("2025-04-12T17:00:00.000Z")
    start_t = -0.5 if include_brackets else t_offset
    end_t = lap_duration + 0.5 if include_brackets else lap_duration - 0.17
    times = np.arange(start_t, end_t, dt_step)
    speeds = np.array([speed_fn(float(t)) for t in times], dtype=float)
    drs_vals = np.full(len(times), np.nan) if drs_missing else np.where(speeds > 280, 14.0, 8.0)
    df = pd.DataFrame(
        {
            "date": [lap_start + pd.Timedelta(seconds=float(t)) for t in times],
            "speed": speeds,
            "throttle": np.where(speeds > 120, 100.0, 40.0),
            "brake": np.where(speeds < 120, 100.0, 0.0),
            "n_gear": np.where(speeds > 250, 8, 4),
            "rpm": 10500.0 + speeds * 3.0,
            "drs": drs_vals,
        }
    )
    lap = pd.Series(
        {
            "lap_number": 5,
            "date_start": lap_start.isoformat(),
            "lap_duration": lap_duration,
            "duration_sector_1": s1,
            "duration_sector_2": s2,
            "duration_sector_3": s3,
            "compound": "SOFT",
            "tyre_age": 1,
        }
    )
    return df, lap


class TestAlignmentAndSectorBoundaryPrecision(unittest.TestCase):
    """Verify exact boundary/sector node insertion, raw mode residuals, and data QC."""

    def test_constant_speed_boundary_interpolation(self) -> None:
        df, lap = _make_synthetic_lap(
            lambda _t: 216.0, lap_duration=90.0, s1=30.0, s2=35.0, s3=25.0, include_brackets=True
        )
        prep = prepare_lap_telemetry(df, lap, "Driver A")
        self.assertTrue(prep.has_start_bracket)
        self.assertTrue(prep.has_end_bracket)
        self.assertAlmostEqual(prep.telemetry["elapsed_time"].iloc[0], 0.0, places=6)
        self.assertAlmostEqual(prep.telemetry["elapsed_time"].iloc[-1], 90.0, places=6)
        self.assertAlmostEqual(prep.raw_distance_total_m, 5400.0, places=2)
        self.assertAlmostEqual(prep.raw_distance_s1_m, 1800.0, places=2)
        self.assertAlmostEqual(prep.raw_distance_s2_m, 3900.0, places=2)

    def test_sector_boundary_between_samples_under_heavy_braking(self) -> None:
        """Regression test: exact S1/S2 nodes inserted before integration eliminate mid-interval error."""
        # Sample timestamps sit at ..., 29.75, 30.00, 30.25 ... while S1 = 29.887 and S1+S2 = 64.913
        # right during an extreme 320 -> 90 km/h speed transition!
        def brake_across_s1_a(t: float) -> float:
            if 29.5 <= t <= 30.5:
                return 320.0 - 230.0 * (t - 29.5)
            if 64.5 <= t <= 65.5:
                return 100.0 + 200.0 * (t - 64.5)
            return 240.0

        def brake_across_s1_b(t: float) -> float:
            if 29.3 <= t <= 30.3:
                return 315.0 - 220.0 * (t - 29.3)
            if 64.1 <= t <= 65.1:
                return 95.0 + 210.0 * (t - 64.1)
            return 244.0

        df_a, lap_a = _make_synthetic_lap(brake_across_s1_a, 90.123, 29.887, 35.026, 25.210, dt_step=0.25)
        df_b, lap_b = _make_synthetic_lap(brake_across_s1_b, 89.611, 29.613, 34.819, 25.179, dt_step=0.25)

        prep_a = prepare_lap_telemetry(df_a, lap_a, "Driver A")
        prep_b = prepare_lap_telemetry(df_b, lap_b, "Driver B")

        # Exact sector-boundary timestamps MUST exist in prepared telemetry
        self.assertTrue(np.any(np.isclose(prep_a.telemetry["elapsed_time"], 29.887, atol=1e-7)))
        self.assertTrue(np.any(np.isclose(prep_a.telemetry["elapsed_time"], 29.887 + 35.026, atol=1e-7)))

        cmp = align_driver_pair(prep_a, lap_a, prep_b, lap_b, sector_anchored=True)
        self.assertAlmostEqual(cmp.checkpoints["start"].error_ms, 0.0, places=5)
        self.assertAlmostEqual(cmp.checkpoints["s1"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["s2"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["finish"].error_ms, 0.0, places=4)

    def test_raw_speed_integration_reports_actual_unanchored_errors(self) -> None:
        """Regression test: Raw Speed Integration must expose true sector residuals instead of FIA values."""
        # Driver B has higher integrated speed bias in S1 (+6%) and lower in S3 (-6%), creating real drift at S1
        def spd_a(t: float) -> float:
            return 220.0

        def spd_b(t: float) -> float:
            if t < 30.0:
                return 236.0
            if t < 65.0:
                return 220.0
            return 204.0

        df_a, lap_a = _make_synthetic_lap(spd_a, 90.0, 30.0, 35.0, 25.0)
        df_b, lap_b = _make_synthetic_lap(spd_b, 89.5, 29.8, 34.9, 24.8)

        prep_a = prepare_lap_telemetry(df_a, lap_a, "Driver A")
        prep_b = prepare_lap_telemetry(df_b, lap_b, "Driver B")

        raw_cmp = align_driver_pair(prep_a, lap_a, prep_b, lap_b, sector_anchored=False)
        self.assertFalse(raw_cmp.sector_anchored)
        # In raw mode, S1 curve delta must deviate noticeably from FIA S1 delta (-0.200s)
        self.assertGreater(abs(raw_cmp.checkpoints["s1"].error_ms), 100.0)
        self.assertNotAlmostEqual(
            raw_cmp.checkpoints["s1"].curve_delta_s,
            raw_cmp.checkpoints["s1"].fia_delta_s,
            places=2,
        )

        # In sector-anchored mode, S1 error collapses to 0.0 ms
        anc_cmp = align_driver_pair(prep_a, lap_a, prep_b, lap_b, sector_anchored=True)
        self.assertTrue(anc_cmp.sector_anchored)
        self.assertAlmostEqual(anc_cmp.checkpoints["s1"].error_ms, 0.0, places=4)

    def test_missing_drs_never_fabricated_as_zero(self) -> None:
        """Regression test: 2026 Active Aero / missing DRS remains NaN & Unavailable, never 0.0%."""
        df_a, lap_a = _make_synthetic_lap(lambda t: 220.0 + 70.0 * np.sin(t / 8.0), 90.0, 30.0, 35.0, 25.0, drs_missing=True)
        df_b, lap_b = _make_synthetic_lap(lambda t: 222.0 + 70.0 * np.sin(t / 8.0), 89.4, 29.8, 34.8, 24.8, drs_missing=True)

        prep_a = prepare_lap_telemetry(df_a, lap_a, "Driver A")
        prep_b = prepare_lap_telemetry(df_b, lap_b, "Driver B")
        self.assertFalse(prep_a.quality.drs_available)
        self.assertEqual(prep_a.quality.drs_coverage_pct, 0.0)

        cmp = align_driver_pair(prep_a, lap_a, prep_b, lap_b)
        self.assertTrue(cmp.grid["drs_a"].isna().all())
        self.assertTrue(cmp.grid["drs_b"].isna().all())

        ma = compute_driver_metrics(prep_a, lap_a)
        self.assertIsNone(ma["DRS Active (%)"])
        self.assertIn("2026 Active Aerodynamics", get_season_regulation_note(2026))

        colors = {"Driver A": "#00A1E8", "Driver B": "#FFD166"}
        fig_stack = build_telemetry_stack(cmp, colors, ["speed", "drs"], "Distance (m)", season_year=2026)
        self.assertIsInstance(fig_stack, go.Figure)
        ann_texts = [a.text for a in fig_stack.layout.annotations]
        self.assertTrue(any("Active Aerodynamics" in t for t in ann_texts))

    def test_quality_validation_rejects_dropouts_and_flags_invalid_values(self) -> None:
        """Regression test: detect dropouts, incomplete coverage, and invalid channel values."""
        # 1. Fatal 8-second telemetry dropout must be rejected
        df_drop, lap = _make_synthetic_lap(lambda _t: 220.0, 90.0, 30.0, 35.0, 25.0)
        t_rel = (df_drop["date"] - pd.to_datetime(lap["date_start"], utc=True)).dt.total_seconds()
        df_drop = df_drop[(t_rel < 40.0) | (t_rel > 48.0)].copy()
        with self.assertRaises(ValueError) as ctx:
            prepare_lap_telemetry(df_drop, lap, "Dropout Driver")
        self.assertIn("dropout", str(ctx.exception).lower())

        # 2. Incomplete coverage (< 80% of lap) must be rejected
        df_short, lap_s = _make_synthetic_lap(lambda _t: 220.0, 90.0, 30.0, 35.0, 25.0, include_brackets=False)
        t_rel_s = (df_short["date"] - pd.to_datetime(lap_s["date_start"], utc=True)).dt.total_seconds()
        df_short = df_short[t_rel_s < 60.0].copy()
        with self.assertRaises(ValueError) as ctx2:
            prepare_lap_telemetry(df_short, lap_s, "Short Driver")
        self.assertIn("coverage", str(ctx2.exception).lower())

        # 3. Moderate 1.8s gap + invalid out-of-range channel values -> accepted with explicit QC warnings
        df_warn, lap_w = _make_synthetic_lap(lambda _t: 220.0, 90.0, 30.0, 35.0, 25.0)
        t_rel_w = (df_warn["date"] - pd.to_datetime(lap_w["date_start"], utc=True)).dt.total_seconds()
        df_warn = df_warn[(t_rel_w < 20.0) | (t_rel_w > 21.8)].copy().reset_index(drop=True)
        df_warn.loc[10, "speed"] = -45.0
        df_warn.loc[11, "n_gear"] = 14
        prep_w = prepare_lap_telemetry(df_warn, lap_w, "Warn Driver")
        self.assertEqual(prep_w.quality.invalid_rows_dropped, 2)
        self.assertGreater(prep_w.quality.max_gap_s, 1.5)
        self.assertTrue(any("sampling gap" in w.lower() for w in prep_w.quality.warnings))
        self.assertTrue(any("invalid" in w.lower() for w in prep_w.quality.warnings))

    def test_missing_location_handled_gracefully(self) -> None:
        df_a, lap_a = _make_synthetic_lap(lambda t: 200.0 + 50.0 * np.sin(t / 7.0), 90.0, 30.0, 35.0, 25.0)
        df_b, lap_b = _make_synthetic_lap(lambda t: 202.0 + 50.0 * np.sin(t / 7.0), 89.5, 29.8, 34.9, 24.8)
        prep_a = prepare_lap_telemetry(df_a, lap_a, "Driver A")
        prep_b = prepare_lap_telemetry(df_b, lap_b, "Driver B")
        cmp = align_driver_pair(prep_a, lap_a, prep_b, lap_b, loc_a=None, loc_b=None)
        self.assertFalse(cmp.has_track_coords)
        self.assertTrue(any("location" in w.lower() for w in cmp.quality_warnings))

        fig = build_circuit_map(cmp, {"Driver A": "#FF8000", "Driver B": "#00D2FF"}, "Test Circuit")
        self.assertIsInstance(fig, go.Figure)
        self.assertTrue(any("unavailable" in a.text.lower() for a in fig.layout.annotations))


class TestRaceControlLapSelectionAndApi(unittest.TestCase):
    """Verify chronological Race Control processing, strict deleted-lap gating, and HTTP 429 retries."""

    def test_chronological_delete_reinstate_and_redelete(self) -> None:
        # Intentionally scrambled row order with timestamps:
        # Lap 7: deleted 17:05 -> reinstated 17:08 -> deleted again 17:12 (final: DELETED)
        # Lap 3: deleted 17:03 -> reinstated 17:09 (final: VALID)
        rc = pd.DataFrame(
            {
                "date": [
                    "2025-04-12T17:12:00Z",
                    "2025-04-12T17:08:00Z",
                    "2025-04-12T17:05:00Z",
                    "2025-04-12T17:09:00Z",
                    "2025-04-12T17:03:00Z",
                ],
                "message": [
                    "CAR 4 (NOR) TIME 1:30.900 DELETED - TRACK LIMITS AT TURN 4 LAP 7",
                    "CAR 4 (NOR) TIME 1:30.900 REINSTATED LAP 7",
                    "CAR 4 (NOR) TIME 1:30.900 DELETED - TRACK LIMITS AT TURN 4 LAP 7",
                    "CAR 18 (STR) TIME 1:33.575 REINSTATED LAP 3",
                    "CAR 18 (STR) TIME 1:33.575 DELETED - TRACK LIMITS AT TURN 13 LAP 3",
                ],
            }
        )
        deleted = parse_deleted_laps(rc)
        self.assertIn((4, 7), deleted)
        self.assertNotIn((18, 3), deleted)

    def test_deleted_laps_never_selected_when_disabled(self) -> None:
        """Regression test: when all timed laps are deleted and include_deleted=False, return empty."""
        laps = pd.DataFrame(
            {
                "lap_number": [1, 2, 3],
                "lap_duration": [None, 90.1, 89.8],
                "has_complete_timing": [False, True, True],
                "is_pit_out_lap": [True, False, False],
                "is_deleted": [False, True, True],
            }
        )
        sel_strict, excl = filter_selectable_laps(laps, include_deleted=False)
        self.assertTrue(sel_strict.empty)
        self.assertEqual(excl, 2)

        sel_allow, excl_allow = filter_selectable_laps(laps, include_deleted=True)
        self.assertEqual(len(sel_allow), 2)
        self.assertEqual(excl_allow, 0)

    def test_race_control_unavailable_explicitly_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = OpenF1Client(cache_dir=Path(tmpdir))
            with patch.object(client, "fetch_df", side_effect=OpenF1Error("API 503")):
                status = client.get_race_control_status(10010)
            self.assertFalse(status.available)
            self.assertEqual(status.deleted_laps, {})
            self.assertIn("could not be independently confirmed", status.status_note.lower())

            with patch.object(client, "fetch_df", return_value=pd.DataFrame()):
                empty_status = client.get_race_control_status(10010)
            self.assertFalse(empty_status.available)

    def test_api_retries_on_http_429_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = OpenF1Client(cache_dir=Path(tmpdir), min_request_interval=0.0, max_retries=3)
            resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0.01"})
            resp_200 = MagicMock(status_code=200, headers={})
            resp_200.json.return_value = [{"session_key": 10010}]
            resp_200.raise_for_status.return_value = None

            with patch.object(client.session, "get", side_effect=[resp_429, resp_200]) as mock_get:
                with patch("f1_telemetry.api.time.sleep"):
                    out = client.fetch_json("sessions", params={"year": 2025}, use_cache=False)
            self.assertEqual(out, [{"session_key": 10010}])
            self.assertEqual(mock_get.call_count, 2)

    def test_url_builder_and_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = OpenF1Client(cache_dir=Path(tmpdir))
            url = client._build_url(
                "car_data",
                params={"session_key": 10010, "driver_number": 4},
                raw_filters=[("date", ">=", "2025-04-12T17:08:40.000Z")],
            )
            self.assertIn("session_key=10010", url)
            self.assertIn("date%3E=2025-04-12T17:08:40.000Z", url)

            sample_payload = [{"speed": 310, "throttle": 100}]
            client._write_cache(url, sample_payload)
            self.assertEqual(client._read_cache(url), sample_payload)


class TestOfflineSampleRealDataAndCharts(unittest.TestCase):
    """Verify documented offline sample, missing-metadata fallback, Bahrain accuracy, and all charts."""

    def test_offline_sample_uses_documented_metadata_and_degrades_honestly(self) -> None:
        # 1. With documented data/sample_metadata.json
        doc_sample = load_offline_bahrain_sample()
        self.assertTrue(doc_sample["metadata_documented"])
        self.assertTrue(doc_sample["race_control_status"].available)
        self.assertEqual(set(doc_sample["laps"]["compound"].tolist()), {"SOFT"})
        self.assertIsNotNone(doc_sample["weather"].get("track_temp_c"))

        # 2. Without sample_metadata.json -> MUST mark unavailable, NEVER hardcode values
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            for fname in ("fastest_laps.csv", "telemetry.csv", "track_data.csv"):
                shutil.copy(DATA_DIR / fname, tmp_path / fname)
            bare_sample = load_offline_bahrain_sample(data_dir=tmp_path)
            self.assertFalse(bare_sample["metadata_documented"])
            self.assertFalse(bare_sample["race_control_status"].available)
            self.assertEqual(bare_sample["weather"], {})
            self.assertEqual(set(bare_sample["laps"]["compound"].tolist()), {"UNAVAILABLE"})

    def test_real_bahrain_2025_q3_accuracy_corners_and_charts(self) -> None:
        sample = load_offline_bahrain_sample()
        laps = sample["laps"]
        tel = sample["telemetry"]
        trk = sample["track"]

        lap_n = laps[laps["driver_name"] == "Lando Norris"].iloc[0]
        lap_p = laps[laps["driver_name"] == "Oscar Piastri"].iloc[0]

        prep_n = prepare_lap_telemetry(tel[tel["driver_name"] == "Lando Norris"], lap_n, "Lando Norris")
        prep_p = prepare_lap_telemetry(tel[tel["driver_name"] == "Oscar Piastri"], lap_p, "Oscar Piastri")
        cmp = align_driver_pair(
            prep_n,
            lap_n,
            prep_p,
            lap_p,
            loc_a=trk[trk["driver_name"] == "Lando Norris"],
            loc_b=trk[trk["driver_name"] == "Oscar Piastri"],
            sector_anchored=True,
        )

        # Exact FIA checkpoint verification (0.000s, -0.223s, -0.327s, -0.426s)
        self.assertAlmostEqual(cmp.checkpoints["start"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["s1"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["s2"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["finish"].error_ms, 0.0, places=4)
        self.assertAlmostEqual(cmp.checkpoints["finish"].curve_delta_s, -0.426, places=4)

        m_n = compute_driver_metrics(prep_n, lap_n)
        m_p = compute_driver_metrics(prep_p, lap_p)
        duty_sum = m_n["Full Throttle (%)"] + m_n["Partial Throttle (%)"] + m_n["Coasting (%)"] + m_n["Braking (%)"]
        self.assertAlmostEqual(duty_sum, 100.0, delta=0.3)
        self.assertGreater(m_n["DRS Active (%)"], 15.0)

        uncert = compute_sampling_uncertainty(cmp)
        self.assertGreater(uncert["brake_point_delta_uncert_m"], 5.0)

        corners = detect_corners_and_braking_zones(cmp)
        self.assertGreaterEqual(len(corners), 6)
        self.assertTrue(all(str(z).startswith("Z") for z in corners["Zone"]))
        self.assertLess(corners.iloc[0]["Est. Zone Δt (B-A s)"], -0.10)

        insights = generate_engineering_insights(cmp, m_n, m_p, corners, season_year=2025)
        self.assertGreaterEqual(len(insights), 4)

        colors = resolve_driver_pair_colors("Lando Norris", "FF8000", "McLaren", "Oscar Piastri", "FF8000", "McLaren")
        raw_cmp = align_driver_pair(prep_n, lap_n, prep_p, lap_p, sector_anchored=False)
        figs = [
            build_telemetry_stack(cmp, colors, ["delta", "speed", "throttle", "brake", "gear", "drs"], "Distance (m)", corners, season_year=2025),
            build_delta_chart(cmp, colors, corners),
            build_delta_chart(raw_cmp, colors, corners),
            build_sector_delta_chart(cmp, colors),
            build_mini_sector_strip(cmp),
            build_input_distribution_chart(m_n, m_p),
            build_corner_breakdown_chart(corners, "Lando Norris", "Oscar Piastri", colors),
            build_circuit_map(cmp, colors, "Bahrain", "Time Gain / Loss (Dominance)", corners_df=corners),
            build_circuit_map(cmp, colors, "Bahrain", "Speed Delta (Driver 2 − Driver 1)", corners_df=corners),
            build_circuit_map(cmp, colors, "Bahrain", "Single-Driver Channel", "Lando Norris", "Braking Zones", corners),
        ]
        for fig in figs:
            self.assertIsInstance(fig, go.Figure)
            self.assertGreater(len(fig.data), 0)


class TestFormattingAndColors(unittest.TestCase):
    """Verify lap time formatting and team color contrast disambiguation."""

    def test_lap_time_and_delta_formatting(self) -> None:
        self.assertEqual(format_lap_time(89.841), "1:29.841")
        self.assertEqual(format_lap_time(65.004), "1:05.004")
        self.assertEqual(format_lap_time(None), "—")
        self.assertEqual(format_delta(-0.426), "-0.426s")
        self.assertEqual(format_delta(0.104), "+0.104s")

    def test_teammate_and_cross_team_colors(self) -> None:
        teammates = resolve_driver_pair_colors("Lando Norris", "FF8000", "McLaren", "Oscar Piastri", "FF8000", "McLaren")
        self.assertGreaterEqual(_color_distance(teammates["Lando Norris"], teammates["Oscar Piastri"]), 100.0)

        cross = resolve_driver_pair_colors("Charles Leclerc", "E8002D", "Ferrari", "Max Verstappen", "3671C6", "Red Bull Racing")
        self.assertEqual(cross["Charles Leclerc"], "#E8002D")
        self.assertEqual(cross["Max Verstappen"], "#3671C6")
        self.assertNotEqual(ensure_dark_bg_readable("#0A0E24"), "#0A0E24")


if __name__ == "__main__":
    unittest.main()
