"""OpenF1 REST API client with system-store TLS, disk caching, retries, and windowed queries.

Key engineering features:
- Uses Python's OS trust store (ssl.create_default_context) with full TLS verification so
  corporate/university networks work without disabling certificate checks.
- Queries car_data and location with server-side ISO date bounds around each lap (+-2.5s),
  reducing payload sizes by ~40x while preserving bracketing samples for exact boundary
  interpolation at t = 0.0 and t = lap_duration.
- Processes FIA Race Control deletions and reinstatements chronologically and explicitly
  reports whether Race Control confirmation was available.
- Enriches laps with Pirelli tyre compound/age (stints) and track weather conditions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager

BASE_URL = "https://api.openf1.org/v1"
DEFAULT_CACHE_DIR = Path(os.environ.get("OPENF1_CACHE_DIR", ".cache/openf1"))
SUPPORTED_SEASONS = [2026, 2025, 2024, 2023]
SUPPORTED_SESSION_TYPES = [
    "Qualifying",
    "Sprint Qualifying",
    "Race",
    "Sprint",
    "Practice 3",
    "Practice 2",
    "Practice 1",
]

# Matches FIA Race Control messages such as:
# "CAR 18 (STR) TIME 1:33.575 DELETED - TRACK LIMITS AT TURN 13 LAP 3 19:03:17"
# "CAR 1 (VER) LAP DELETED - TRACK LIMITS AT TURN 15 LAP 3 19:06:32"
_DELETED_LAP_PATTERN = re.compile(
    r"CAR\s+(\d+)\s+\([^)]+\).*?DELETED.*?\bLAP\s+(\d+)\b",
    re.IGNORECASE,
)
_CAR_PATTERN = re.compile(r"CAR\s+(\d+)", re.IGNORECASE)
_LAP_PATTERN = re.compile(r"\bLAP\s+(\d+)\b", re.IGNORECASE)


class OpenF1Error(RuntimeError):
    """Raised when an OpenF1 API request fails or returns unusable data."""


@dataclass
class RaceControlStatus:
    """Result of checking FIA Race Control for lap deletions and reinstatements."""

    deleted_laps: dict[tuple[int, int], str] = field(default_factory=dict)
    available: bool = True
    message_count: int = 0
    status_note: str = ""


class _SystemSSLAdapter(HTTPAdapter):
    """HTTPS adapter using the operating system's verified CA store."""

    def init_poolmanager(self, connections: int, maxsize: int, block: bool = False, **pool_kwargs: Any) -> None:
        ctx = ssl.create_default_context()
        pool_kwargs["ssl_context"] = ctx
        self.poolmanager = PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )


def parse_deleted_laps(race_control_df: pd.DataFrame) -> dict[tuple[int, int], str]:
    """Parse FIA Race Control messages chronologically to identify deleted laps.

    Events are sorted by timestamp (preserving original row order as a tiebreaker) so
    reinstatements and subsequent re-deletions are resolved in true chronological order.

    Returns a mapping of (driver_number, lap_number) -> latest deletion message.
    """
    deleted: dict[tuple[int, int], str] = {}
    if race_control_df is None or race_control_df.empty or "message" not in race_control_df.columns:
        return deleted

    df = race_control_df.copy()
    df["_orig_idx"] = range(len(df))
    if "date" in df.columns:
        df["_sort_dt"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
        df = df.sort_values(["_sort_dt", "_orig_idx"], na_position="last")
    else:
        df = df.sort_values("_orig_idx")

    for msg in df["message"].dropna().astype(str):
        upper = msg.upper()
        if "REINSTATED" in upper:
            car_match = _CAR_PATTERN.search(msg)
            lap_match = _LAP_PATTERN.search(msg)
            if car_match and lap_match:
                deleted.pop((int(car_match.group(1)), int(lap_match.group(1))), None)
            continue

        if "DELETED" in upper:
            match = _DELETED_LAP_PATTERN.search(msg)
            if match:
                driver_num = int(match.group(1))
                lap_num = int(match.group(2))
                deleted[(driver_num, lap_num)] = msg.strip()

    return deleted


def filter_selectable_laps(
    laps_df: pd.DataFrame,
    include_deleted: bool = False,
) -> tuple[pd.DataFrame, int]:
    """Filter driver laps to complete non-pit-out timed laps, strictly honoring include_deleted.

    When include_deleted is False, FIA-deleted laps are NEVER returned—even if all timed
    laps for a driver were deleted.

    Returns (selectable_laps_df, excluded_deleted_count).
    """
    if laps_df is None or laps_df.empty:
        return pd.DataFrame(), 0

    complete_timed = laps_df[laps_df["has_complete_timing"] & (~laps_df["is_pit_out_lap"])].copy()
    if complete_timed.empty:
        return complete_timed, 0

    is_del = complete_timed["is_deleted"].fillna(False).astype(bool)
    if include_deleted:
        return complete_timed.reset_index(drop=True), 0

    excluded_deleted = int(is_del.sum())
    valid = complete_timed[~is_del].copy().reset_index(drop=True)
    return valid, excluded_deleted


def _format_iso_utc(ts: pd.Timestamp) -> str:
    """Format a UTC timestamp cleanly for OpenF1 inequality query parameters."""
    utc_ts = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    return utc_ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class OpenF1Client:
    """OpenF1 client with verified OS-store TLS, local disk caching, and retry logic."""

    def __init__(
        self,
        base_url: str = BASE_URL,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        cache_ttl_seconds: int = 86400 * 7,
        min_request_interval: float = 0.35,
        timeout: int = 30,
        max_retries: int = 3,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_ttl_seconds = cache_ttl_seconds
        self.min_request_interval = min_request_interval
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_request_ts = 0.0

        self.session = requests.Session()
        self.session.mount("https://", _SystemSSLAdapter())
        self.session.headers.update({"User-Agent": "F1-Telemetry-Analyzer/2.1"})

        token = api_key or os.environ.get("OPENF1_API_KEY")
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _build_url(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        raw_filters: list[tuple[str, str, str]] | None = None,
    ) -> str:
        """Build OpenF1 URL supporting comparison operators like date>= and date<=."""
        parts: list[str] = []
        if params:
            for key in sorted(params.keys()):
                val = params[key]
                if val is not None:
                    parts.append(urlencode({key: val}))
        if raw_filters:
            for field_name, op, val in raw_filters:
                encoded_op = op.replace(">", "%3E").replace("<", "%3C")
                parts.append(f"{field_name}{encoded_op}{val}")
        query = "&".join(parts)
        return f"{self.base_url}/{endpoint}?{query}" if query else f"{self.base_url}/{endpoint}"

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, url: str) -> list[dict[str, Any]] | None:
        path = self._cache_path(url)
        if path is None or not path.exists():
            return None
        age = time.time() - path.stat().st_mtime
        if age > self.cache_ttl_seconds:
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, list):
                return payload
        except (OSError, json.JSONDecodeError):
            return None
        return None

    def _write_cache(self, url: str, data: list[dict[str, Any]]) -> None:
        path = self._cache_path(url)
        if path is None:
            return
        try:
            tmp = path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(data, fh)
            tmp.replace(path)
        except OSError:
            pass

    def fetch_json(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        raw_filters: list[tuple[str, str, str]] | None = None,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Fetch JSON list from OpenF1 with disk cache, pacing, and exponential backoff."""
        url = self._build_url(endpoint, params=params, raw_filters=raw_filters)

        if use_cache:
            cached = self._read_cache(url)
            if cached is not None:
                return cached

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            elapsed = time.time() - self._last_request_ts
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed)

            try:
                self._last_request_ts = time.time()
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    retry_after_raw = resp.headers.get("Retry-After")
                    try:
                        wait_s = float(retry_after_raw) if retry_after_raw else 1.2 * (2**attempt)
                    except ValueError:
                        wait_s = 1.2 * (2**attempt)
                    time.sleep(min(max(wait_s, 0.2), 6.0))
                    last_error = OpenF1Error(f"OpenF1 returned HTTP {resp.status_code} for /{endpoint}")
                    continue
                if resp.status_code == 404:
                    return []
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, list):
                    raise OpenF1Error(f"Unexpected non-list payload from /{endpoint}")
                if use_cache and payload:
                    self._write_cache(url, payload)
                return payload
            except requests.RequestException as exc:
                last_error = exc
                time.sleep(min(0.8 * (2**attempt), 4.0))

        raise OpenF1Error(f"Failed to query OpenF1 /{endpoint}: {last_error}") from last_error

    def fetch_df(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        raw_filters: list[tuple[str, str, str]] | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        rows = self.fetch_json(endpoint, params=params, raw_filters=raw_filters, use_cache=use_cache)
        return pd.DataFrame(rows)

    def get_sessions(self, year: int, session_name: str = "Qualifying") -> pd.DataFrame:
        """Return non-cancelled sessions for a season and session type, sorted chronologically."""
        df = self.fetch_df("sessions", params={"year": year, "session_name": session_name})
        if df.empty:
            return df

        if "is_cancelled" in df.columns:
            df = df[df["is_cancelled"].fillna(False) == False].copy()  # noqa: E712

        df["date_start_dt"] = pd.to_datetime(df["date_start"], format="mixed", utc=True, errors="coerce")
        df = df.sort_values("date_start_dt").reset_index(drop=True)
        df["round_num"] = range(1, len(df) + 1)

        country = df.get("country_name", pd.Series("", index=df.index)).fillna("")
        circuit = df.get("circuit_short_name", pd.Series("", index=df.index)).fillna("")
        df["session_label"] = [
            f"R{r:02d} · {c} ({cir})" if c and cir else f"R{r:02d} · {c or cir}"
            for r, c, cir in zip(df["round_num"], country, circuit)
        ]
        return df

    def get_drivers(self, session_key: int) -> pd.DataFrame:
        """Return deduplicated drivers with team metadata and colors."""
        df = self.fetch_df("drivers", params={"session_key": session_key})
        if df.empty:
            return df

        df = df.drop_duplicates(subset=["driver_number"]).copy()
        first = df.get("first_name", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
        last = df.get("last_name", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
        full = df.get("full_name", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()
        acro = df.get("name_acronym", pd.Series("", index=df.index)).fillna("").astype(str).str.strip()

        names = []
        for f, l, fl, a, num in zip(first, last, full, acro, df["driver_number"]):
            if f and l:
                names.append(f"{f} {l}")
            elif fl:
                names.append(fl.title())
            elif a:
                names.append(f"{a} #{num}")
            else:
                names.append(f"Driver #{num}")

        df["driver_name"] = names
        df["name_acronym"] = [a if a else n.split()[-1][:3].upper() for a, n in zip(acro, names)]
        df["team_name"] = df.get("team_name", pd.Series("Unknown", index=df.index)).fillna("Unknown")
        df["team_colour"] = df.get("team_colour", pd.Series("", index=df.index)).fillna("").astype(str)
        return df.sort_values(["team_name", "driver_name"]).reset_index(drop=True)

    def get_race_control_status(self, session_key: int) -> RaceControlStatus:
        """Fetch FIA Race Control messages and return deletion map plus confirmation status."""
        try:
            rc = self.fetch_df("race_control", params={"session_key": session_key})
        except OpenF1Error as exc:
            return RaceControlStatus(
                deleted_laps={},
                available=False,
                message_count=0,
                status_note=(
                    f"FIA Race Control feed could not be retrieved ({exc}); "
                    "lap deletion validity could not be independently confirmed."
                ),
            )

        if rc.empty:
            return RaceControlStatus(
                deleted_laps={},
                available=False,
                message_count=0,
                status_note=(
                    "No FIA Race Control messages returned for this session; "
                    "lap deletion validity could not be independently confirmed."
                ),
            )

        deleted = parse_deleted_laps(rc)
        return RaceControlStatus(
            deleted_laps=deleted,
            available=True,
            message_count=len(rc),
            status_note=f"Confirmed against {len(rc)} FIA Race Control messages ({len(deleted)} deleted lap(s)).",
        )

    def get_deleted_laps(self, session_key: int) -> dict[tuple[int, int], str]:
        """Convenience wrapper returning the deleted-lap mapping."""
        return self.get_race_control_status(session_key).deleted_laps

    def get_stints(self, session_key: int, driver_number: int) -> pd.DataFrame:
        """Return tyre stints for a driver in a session."""
        try:
            return self.fetch_df("stints", params={"session_key": session_key, "driver_number": driver_number})
        except OpenF1Error:
            return pd.DataFrame()

    def get_session_weather(self, session_key: int, target_time: pd.Timestamp | None = None) -> dict[str, Any]:
        """Return weather snapshot closest to target_time (or session median)."""
        try:
            df = self.fetch_df("weather", params={"session_key": session_key})
        except OpenF1Error:
            return {}
        return extract_weather_snapshot(df, target_time=target_time)

    def get_driver_laps(
        self,
        session_key: int,
        driver_number: int,
        deleted_laps: dict[tuple[int, int], str] | None = None,
        race_control_confirmed: bool | None = None,
    ) -> pd.DataFrame:
        """Return all laps for a driver, enriched with tyre compound, age, and deleted-lap flags."""
        laps = self.fetch_df("laps", params={"session_key": session_key, "driver_number": driver_number})
        if laps.empty:
            return laps

        if deleted_laps is None:
            rc_status = self.get_race_control_status(session_key)
            del_map = rc_status.deleted_laps
            rc_ok = rc_status.available
        else:
            del_map = deleted_laps
            rc_ok = True if race_control_confirmed is None else bool(race_control_confirmed)

        stints = self.get_stints(session_key, driver_number)
        return enrich_driver_laps(
            laps,
            driver_number=driver_number,
            deleted_laps=del_map,
            stints=stints,
            race_control_confirmed=rc_ok,
        )

    def get_lap_telemetry(
        self,
        session_key: int,
        driver_number: int,
        lap_start: pd.Timestamp,
        lap_duration: float,
        pad_seconds: float = 2.5,
    ) -> pd.DataFrame:
        """Fetch time-windowed car_data including bracketing samples around [lap_start, lap_end].

        Preserves missing values (such as unpopulated DRS in 2026 Active Aero sessions) as NaN
        rather than silently replacing them with zero.
        """
        window_start = lap_start - pd.Timedelta(seconds=pad_seconds)
        window_end = lap_start + pd.Timedelta(seconds=lap_duration + pad_seconds)

        df = self.fetch_df(
            "car_data",
            params={"session_key": session_key, "driver_number": driver_number},
            raw_filters=[
                ("date", ">=", _format_iso_utc(window_start)),
                ("date", "<=", _format_iso_utc(window_end)),
            ],
        )
        if df.empty:
            raise OpenF1Error(f"No car telemetry returned for driver #{driver_number} in this lap window.")

        df["date"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
        for col in ["speed", "throttle", "brake", "n_gear", "rpm", "drs"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date"])
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        return df

    def get_lap_location(
        self,
        session_key: int,
        driver_number: int,
        lap_start: pd.Timestamp,
        lap_duration: float,
        pad_seconds: float = 2.5,
    ) -> pd.DataFrame:
        """Fetch time-windowed 3D track coordinates (x, y, z) around [lap_start, lap_end]."""
        window_start = lap_start - pd.Timedelta(seconds=pad_seconds)
        window_end = lap_start + pd.Timedelta(seconds=lap_duration + pad_seconds)

        try:
            df = self.fetch_df(
                "location",
                params={"session_key": session_key, "driver_number": driver_number},
                raw_filters=[
                    ("date", ">=", _format_iso_utc(window_start)),
                    ("date", "<=", _format_iso_utc(window_end)),
                ],
            )
        except OpenF1Error:
            return pd.DataFrame(columns=["date", "x", "y", "z"])

        if df.empty:
            return pd.DataFrame(columns=["date", "x", "y", "z"])

        df["date"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
        for col in ["x", "y", "z"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date", "x", "y"])
        df = df[(df["x"] != 0) | (df["y"] != 0)]
        df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
        return df


def extract_weather_snapshot(
    weather_df: pd.DataFrame,
    target_time: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Extract the weather sample closest to target_time from an OpenF1 weather DataFrame."""
    if weather_df is None or weather_df.empty or "date" not in weather_df.columns:
        return {}
    df = weather_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"], format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["date_dt"]).sort_values("date_dt")
    if df.empty:
        return {}

    if target_time is not None:
        idx = (df["date_dt"] - target_time).abs().idxmin()
        row = df.loc[idx]
    else:
        row = df.iloc[len(df) // 2]

    return {
        "air_temp_c": float(row["air_temperature"]) if pd.notna(row.get("air_temperature")) else None,
        "track_temp_c": float(row["track_temperature"]) if pd.notna(row.get("track_temperature")) else None,
        "humidity_pct": float(row["humidity"]) if pd.notna(row.get("humidity")) else None,
        "wind_speed_ms": float(row["wind_speed"]) if pd.notna(row.get("wind_speed")) else None,
        "rainfall": bool(row.get("rainfall", 0)) if pd.notna(row.get("rainfall")) else None,
    }


def enrich_driver_laps(
    laps_df: pd.DataFrame,
    driver_number: int,
    deleted_laps: dict[tuple[int, int], str],
    stints: pd.DataFrame | None = None,
    race_control_confirmed: bool = True,
) -> pd.DataFrame:
    """Attach tyre compound/age, deleted flags, and timing validity to raw OpenF1 laps."""
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    laps = laps_df.copy()
    laps["lap_number"] = pd.to_numeric(laps["lap_number"], errors="coerce").astype("Int64")
    for col in [
        "lap_duration",
        "duration_sector_1",
        "duration_sector_2",
        "duration_sector_3",
        "i1_speed",
        "i2_speed",
        "st_speed",
    ]:
        if col in laps.columns:
            laps[col] = pd.to_numeric(laps[col], errors="coerce")
        else:
            laps[col] = pd.NA

    if "is_pit_out_lap" in laps.columns:
        laps["is_pit_out_lap"] = laps["is_pit_out_lap"].fillna(False).astype(bool)
    else:
        laps["is_pit_out_lap"] = False

    laps["is_deleted"] = [
        (int(driver_number), int(ln)) in deleted_laps if pd.notna(ln) else False
        for ln in laps["lap_number"]
    ]
    laps["delete_reason"] = [
        deleted_laps.get((int(driver_number), int(ln)), "") if pd.notna(ln) else ""
        for ln in laps["lap_number"]
    ]
    laps["race_control_confirmed"] = bool(race_control_confirmed)

    stints_clean = pd.DataFrame()
    if stints is not None and not stints.empty and {"lap_start", "lap_end"}.issubset(stints.columns):
        stints_clean = stints.copy()
        if "driver_number" in stints_clean.columns:
            stints_clean = stints_clean[
                pd.to_numeric(stints_clean["driver_number"], errors="coerce") == int(driver_number)
            ]
        stints_clean["lap_start"] = pd.to_numeric(stints_clean["lap_start"], errors="coerce").fillna(0)
        stints_clean["lap_end"] = pd.to_numeric(stints_clean["lap_end"], errors="coerce").fillna(9999)

    compounds: list[str] = []
    tyre_ages: list[int | None] = []
    for ln in laps["lap_number"]:
        comp = "UNAVAILABLE"
        age: int | None = None
        if pd.notna(ln) and not stints_clean.empty:
            ln_int = int(ln)
            match = stints_clean[(stints_clean["lap_start"] <= ln_int) & (stints_clean["lap_end"] >= ln_int)]
            if not match.empty:
                stint = match.iloc[-1]
                raw_comp = stint.get("compound")
                if pd.notna(raw_comp) and str(raw_comp).strip():
                    comp = str(raw_comp).strip().upper()
                base_age = stint.get("tyre_age_at_start")
                if pd.notna(base_age):
                    age = int(base_age) + (ln_int - int(stint["lap_start"]))
        compounds.append(comp)
        tyre_ages.append(age)

    laps["compound"] = compounds
    laps["tyre_age"] = tyre_ages

    has_complete_timing = (
        laps["lap_duration"].notna()
        & laps["date_start"].notna()
        & laps["duration_sector_1"].notna()
        & laps["duration_sector_2"].notna()
        & laps["duration_sector_3"].notna()
        & (laps["lap_duration"] > 0)
    )
    laps["has_complete_timing"] = has_complete_timing
    laps["is_valid_timed"] = has_complete_timing & (~laps["is_pit_out_lap"]) & (~laps["is_deleted"])

    return laps.sort_values("lap_number").reset_index(drop=True)
