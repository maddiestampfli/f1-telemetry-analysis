# Formula 1 Telemetry & Performance Engineering Analyzer

[![Tests](https://github.com/maddiestampfli/f1-telemetry-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/maddiestampfli/f1-telemetry-analysis/actions/workflows/tests.yml)

An interactive motorsport performance engineering workstation built in Python for comparing Formula 1 driver telemetry across the **2023–2026** seasons (**Qualifying, Sprint Qualifying, Race, Sprint, and Practice 1–3**) using live **OpenF1** timing, car telemetry, stint, weather, Race Control, and track coordinate feeds.

Built around **signal integrity, exact FIA timing-loop alignment, explicit telemetry uncertainty, transparent data provenance, and quantitative observation-vs-hypothesis discipline**.

---

## Dashboard Preview

### Overview & Automated Race Engineering Brief
![Overview and Engineering Brief](docs/screenshots/overview_engineering_brief.png)

### Synchronized Multi-Channel Telemetry Stack
![Synchronized Telemetry Traces](docs/screenshots/telemetry_traces.png)

### Sector-Anchored Lap Time Delta & Corner Decomposition
![Cumulative Lap Time Delta](docs/screenshots/lap_delta_corners.png)

### Interactive Track Dominance Map (Time Gain / Loss)
![Circuit Dominance Map](docs/screenshots/circuit_dominance_map.png)

---

## Core Engineering Capabilities

- **Multi-Season & Multi-Session Coverage (2023–2026):** Compare any two drivers across Qualifying, Sprint Qualifying, Race, Sprint, and Practice 1–3—selecting either each driver's fastest legal lap or any individual timed lap from the session.
- **Chronological FIA Track-Limits Verification:** Parses `/v1/race_control` messages in timestamp order to resolve deletions, reinstatements, and re-deletions. When `"Allow FIA track-limits deleted laps"` is unchecked, deleted laps are strictly excluded and can never be selected as valid; if Race Control data is unavailable, a clear validity notice is displayed.
- **Telemetry Quality Validation:** Automatically checks physical channel bounds (`speed`, `throttle`, `brake`, `n_gear`, `rpm`), sampling gaps, and lap coverage before alignment. Rejects severely incomplete or dropped-out telemetry (`< 80%` lap coverage, `> 6.0 s` gap, or `< 15` valid in-lap samples) and surfaces non-fatal quality notices (`> 1.0 s` gap, unbracketed boundaries, filtered invalid rows, missing location or DRS data).
- **Exact Boundary & Sector-Loop Insertion + Sector-Anchored Alignment:**
  - Fetches a **±2.5 s buffer** around `[lap_start, lap_end]` and synthesizes exact interpolated nodes at `t = 0.000 s`, `t = t_S1`, `t = t_S1 + t_S2`, and `t = lap_duration` **prior to** trapezoidal integration.
  - Maps each driver's estimated wheel-speed distance piecewise across the shared mean FIA sector loop distances (`Start`, `S1`, `S2`, `Finish`) so the delta curve matches official FIA timing to `< 0.01 ms`.
  - Includes a **Raw Speed Integration** toggle that disables sector anchoring and displays actual calculated sector curve values and residuals (`Curve − FIA` in ms).
- **Season-Aware Telemetry (Including 2026 Active Aerodynamics):** Preserves missing channels as `NaN` rather than silently coercing them to `0`. Verified across 2026 sessions: OpenF1 retains the legacy `drs` column as null because 2026 regulations replaced DRS with Active Aerodynamics; the analyzer explicitly marks DRS/Active Aero as **Unavailable** instead of `0.0%`.
- **Corner & Braking-Zone Estimates with Sampling Uncertainty:** Detects shared corner speed minima along the aligned estimated distance grid, numbers them chronologically (`Z1`, `Z2`, … with estimated distance and sector rather than unverified official turn numbers), and reports explicit sampling discretization uncertainty derived from actual median packet spacing (`~3.7 Hz`).
- **Disciplined Race Engineering Brief:** Separates **Observed FIA Timing / Telemetry** from **Possible Engineering Hypotheses** (acknowledging that aero setup, tow/slipstream, wind, fuel, ERS deployment, and driver technique cannot be uniquely isolated from public car telemetry alone).
- **3-Mode Interactive Circuit Map:**
  1. **Time Gain / Loss (Dominance):** Continuous track segments colored by smoothed local $d\Delta t / ds$.
  2. **Speed Delta Map:** Diverging km/h speed difference overlaid around the track.
  3. **Single-Driver Channel Overlay:** Speed, Throttle, Braking Zones, Gear, or DRS Active (when populated), with `S/F`, `S1`, `S2`, and corner zone pins.
- **Documented Offline Sample & Persistent Disk Caching:** Windowed OpenF1 queries cut telemetry payload size by ~40× compared to full-session downloads, backed by local JSON caching (`.cache/openf1/`) and a documented **2025 Bahrain GP Qualifying** offline bundle (`data/fastest_laps.csv`, `data/telemetry.csv`, `data/track_data.csv`, and verbatim OpenF1 `data/sample_metadata.json`). If archived metadata is absent, tyre, weather, and Race Control fields degrade honestly to `Unavailable`.

---

## Accuracy Verification: 2025 Bahrain GP Qualifying (Norris vs. Piastri)

Naive slicing (`date >= lap_start` & `date <= lap_end`) on ~3.7 Hz telemetry truncates up to ~300 ms (~25 m at 300 km/h) at both ends of the lap, producing large spatial and timing errors:

| Checkpoint | Official FIA Timing (`PIA − NOR`) | Naive Normalized Telemetry | Sector-Anchored Analyzer |
| :--- | :---: | :---: | :---: |
| **Start Line (`0 m`)** | `0.000 s` | `-0.214 s` (err: 214 ms) | **`+0.000 s`** (`0.0 ms` err) |
| **Sector 1 Loop** | `-0.223 s` | Drifted | **`-0.223 s`** (`0.0 ms` err) |
| **Sector 2 Loop** | `-0.327 s` | Drifted | **`-0.327 s`** (`0.0 ms` err) |
| **Finish Line** | `-0.426 s` | `-0.694 s` (err: 268 ms) | **`-0.426 s`** (`0.0 ms` err) |

Live verification across **7 historical OpenF1 sessions (2023–2026)**—including 2025 Bahrain Qualifying & Race, 2025 China Sprint Qualifying, 2024 Monaco Qualifying, 2024 Bahrain Practice 2, 2023 Monza Qualifying, and 2026 Australia Qualifying—confirmed **`0.0000 ms`** checkpoint error in Sector-Anchored mode while exposing true unanchored wheel-speed integration drift (`1 ms` to `102 ms` at S1) in Raw Speed Integration mode.

---

## Architecture

```text
f1-telemetry-analysis/
├── app.py                        # Streamlit race-engineering dashboard entry point
├── f1_telemetry/
│   ├── __init__.py
│   ├── api.py                    # OpenF1 REST client (OS-store TLS, retries, disk cache, windowed queries, chronological Race Control)
│   ├── alignment.py              # Channel QC, exact boundary & sector-loop interpolation, trapezoidal ∫v dt, sector-anchored & raw alignment
│   ├── metrics.py                # Direct FIA vs. derived telemetry metrics, uncertainty bounds, corner estimates, observation/hypothesis brief
│   ├── colors.py                 # Official constructor colors, Pirelli tyre badges, dark-theme legibility, teammate disambiguation
│   ├── charts.py                 # Dark-theme Plotly builders (telemetry stack, delta, sectors, mini-sectors, track maps)
│   └── sample_data.py            # Bundled 2025 Bahrain Q3 offline loader using documented OpenF1 metadata (with honest unavailable fallback)
├── tests/
│   └── test_telemetry_engine.py  # 15-test automated unit & regression suite
├── data/                         # Verified 2025 Bahrain Q3 raw OpenF1 CSVs + verbatim sample_metadata.json
├── docs/screenshots/             # Verified UI screenshots
├── .streamlit/config.toml        # Motorsport dark slate theme configuration
├── .env.example                  # Optional OpenF1 API key & cache directory template
├── .gitignore                    # Excludes .venv/, .cache/, .backup/, .env, secrets
└── requirements.txt              # Verified minimum dependency versions (Streamlit >= 1.50, Plotly >= 6.0)
```

---

## Installation & Running Locally

### 1. Prerequisites
- Python **3.10+** (verified on Python 3.14)

### 2. Setup
```bash
git clone https://github.com/maddiestampfli/f1-telemetry-analysis.git
cd f1-telemetry-analysis

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Optional Environment Configuration
Public historical OpenF1 endpoints require no API key. If you use an authenticated OpenF1 tier or custom cache directory, copy `.env.example` to `.env` (never commit `.env`):
```bash
cp .env.example .env
```

### 4. Launch the Application
```bash
streamlit run app.py
```
The dashboard opens at `http://localhost:8501`.

### 5. Run the Automated Test Suite
```bash
python -m unittest discover -s tests -v
```

---

## Methodology & Known Limitations

### Data Provenance: Direct Measurements vs. Derived Estimates
- **Directly Retrieved (OpenF1 / FIA Timing):** Official lap duration, Sector 1/2/3 times, intermediate speed traps (`I1`, `I2`, `ST`), FIA mini-sector codes (`2048` yellow / `2049` green / `2051` purple), Pirelli tyre compounds & stint ages (`/v1/stints`), weather (`/v1/weather`), and FIA Race Control messages (`/v1/race_control`).
- **Derived Telemetry Estimates:** Wheel-speed integrated track distance ($s = \int v\,dt$, distinct from official FIA homologated circuit length), sector-anchored alignment, continuous lap-time delta $\Delta t(s)$, local gain rate $d\Delta t / ds$, time-weighted mean speed, input duty cycle, smoothed longitudinal $g$, and chronological corner-zone estimates.

### Physical & Telemetry Limitations
1. **Estimated Distance vs. Official Circuit Length:** Integrating car wheel speed produces an estimated path distance that typically differs by ~0.5–1.5% from FIA homologated centerline circuit length (e.g., ~5,366 m integrated vs. 5,412 m official at Bahrain) due to racing-line geometry, tyre slip, and ~3.7 Hz trapezoidal discretization.
2. **Sampling Resolution (~3.7 Hz):** Public OpenF1 `car_data` packets arrive roughly every 240–270 ms (~20 m of travel at 300 km/h). Derived paired braking-point deltas carry ~±14 m discretization uncertainty and peak longitudinal $g$ estimates carry ~±0.3 g uncertainty compared to internal F1 team 100–500 Hz ECU telemetry.
3. **Binary Brake Channel:** OpenF1 exposes `brake` as a `0`/`100` pressure-switch flag rather than analog hydraulic pressure (bar), so progressive trail-braking release profiles cannot be observed.
4. **2026 Active Aerodynamics:** OpenF1's legacy `drs` column is null across 2026 sessions; active aero deployment is explicitly reported as unavailable rather than zero.
5. **Corner Zone Numbering:** Detected speed minima are labeled chronologically (`Z1`, `Z2`, … with estimated distance and sector) rather than assigning unverified circuit-specific official FIA corner numbers.
6. **Unofficial Educational Project:** All data is sourced from the public [OpenF1 API](https://openf1.org). Formula 1, F1, and constructor names are trademarks of their respective owners.

---

## Deployment Readiness (GitHub & Streamlit Community Cloud)
This repository is pre-configured for GitHub publication and Streamlit Community Cloud deployment:
- [.gitignore](.gitignore) excludes `.venv/`, `.cache/`, `.backup/`, `.env`, and `.streamlit/secrets.toml`.
- [requirements.txt](requirements.txt) specifies minimum versions compatible with every Streamlit (`width="stretch"`, `>=1.50.0`) and Plotly (`>=6.0.0`) API used.
- No secrets, API tokens, or hardcoded local paths exist in source code.
- Entry point: `app.py`.
