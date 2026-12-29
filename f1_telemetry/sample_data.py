"""Offline bundled sample dataset loader (2025 Bahrain GP Qualifying: Norris vs Piastri).

Loads raw OpenF1 CSV exports alongside verbatim documented OpenF1 metadata
(data/sample_metadata.json: drivers, stints, weather, race_control). If metadata is
absent, tyre compound/age, weather, and Race Control confirmation are explicitly marked
as unavailable rather than hardcoded.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd

from f1_telemetry.api import (
    RaceControlStatus,
    enrich_driver_laps,
    extract_weather_snapshot,
    parse_deleted_laps,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def has_offline_sample(data_dir: Path | None = None) -> bool:
    base = data_dir or DATA_DIR
    return (
        (base / "fastest_laps.csv").exists()
        and (base / "telemetry.csv").exists()
        and (base / "track_data.csv").exists()
    )


def _parse_segments(val: Any) -> list[int]:
    if isinstance(val, list):
        return val
    if pd.isna(val):
        return []
    try:
        parsed = ast.literal_eval(str(val))
        return list(parsed) if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def load_offline_bahrain_sample(data_dir: Path | None = None) -> dict[str, Any]:
    """Load the verified 2025 Bahrain GP Qualifying sample with documented metadata."""
    base = data_dir or DATA_DIR
    laps_raw = pd.read_csv(base / "fastest_laps.csv")
    tel_df = pd.read_csv(base / "telemetry.csv")
    trk_df = pd.read_csv(base / "track_data.csv")

    tel_df["date"] = pd.to_datetime(tel_df["date"], format="mixed", utc=True)
    trk_df["date"] = pd.to_datetime(trk_df["date"], format="mixed", utc=True)

    for seg_col in ["segments_sector_1", "segments_sector_2", "segments_sector_3"]:
        if seg_col in laps_raw.columns:
            laps_raw[seg_col] = laps_raw[seg_col].apply(_parse_segments)

    meta_path = base / "sample_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rc_df = pd.DataFrame(meta.get("race_control", []))
        deleted_laps = parse_deleted_laps(rc_df)
        rc_status = RaceControlStatus(
            deleted_laps=deleted_laps,
            available=not rc_df.empty,
            message_count=len(rc_df),
            status_note=(
                f"Confirmed via archived OpenF1 Race Control ({len(rc_df)} messages, {len(deleted_laps)} deleted lap(s))."
                if not rc_df.empty
                else "Archived Race Control messages missing; lap deletion validity could not be independently confirmed."
            ),
        )
        stints_df = pd.DataFrame(meta.get("stints", []))
        weather_df = pd.DataFrame(meta.get("weather", []))
        target_ts = pd.to_datetime(laps_raw["date_start"].iloc[0], utc=True) if not laps_raw.empty else None
        weather = extract_weather_snapshot(weather_df, target_time=target_ts)

        drivers_meta: dict[str, dict[str, Any]] = {}
        for d in meta.get("drivers", []):
            full_name = f"{d.get('first_name', '')} {d.get('last_name', '')}".strip() or str(d.get("full_name", ""))
            drivers_meta[full_name] = {
                "driver_number": int(d["driver_number"]),
                "driver_name": full_name,
                "name_acronym": str(d.get("name_acronym") or full_name[:3].upper()),
                "team_name": str(d.get("team_name") or "Unavailable"),
                "team_colour": str(d.get("team_colour") or ""),
            }
        metadata_documented = True
    else:
        rc_status = RaceControlStatus(
            deleted_laps={},
            available=False,
            message_count=0,
            status_note="Offline CSV bundle has no archived Race Control file; lap deletion validity could not be independently confirmed.",
        )
        stints_df = pd.DataFrame()
        weather = {}
        drivers_meta = {}
        for _, row in laps_raw.iterrows():
            dname = str(row["driver_name"])
            drivers_meta[dname] = {
                "driver_number": int(row["driver_number"]),
                "driver_name": dname,
                "name_acronym": dname.split()[-1][:3].upper(),
                "team_name": "Unavailable (offline CSV)",
                "team_colour": "",
            }
        metadata_documented = False

    enriched_frames = []
    for _, row in laps_raw.iterrows():
        dnum = int(row["driver_number"])
        one = pd.DataFrame([row])
        enriched = enrich_driver_laps(
            one,
            driver_number=dnum,
            deleted_laps=rc_status.deleted_laps,
            stints=stints_df,
            race_control_confirmed=rc_status.available,
        )
        enriched["driver_name"] = row["driver_name"]
        enriched_frames.append(enriched)
    laps_df = pd.concat(enriched_frames, ignore_index=True)

    return {
        "year": 2025,
        "session_name": "Qualifying",
        "session_label": "R04 · Bahrain (Sakhir)",
        "circuit": "Bahrain (Sakhir)",
        "session_key": 10010,
        "drivers_meta": drivers_meta,
        "laps": laps_df,
        "telemetry": tel_df,
        "track": trk_df,
        "weather": weather,
        "race_control_status": rc_status,
        "metadata_documented": metadata_documented,
    }
