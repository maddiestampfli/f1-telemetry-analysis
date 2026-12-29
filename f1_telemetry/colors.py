"""Authentic F1 team color palette, dark-theme legibility guard, and teammate disambiguation."""

from __future__ import annotations

import colorsys

# Curated fallback hex colors for 2023-2026 F1 constructors (when OpenF1 omits team_colour)
TEAM_FALLBACK_COLORS: dict[str, str] = {
    "McLaren": "#FF8000",
    "Ferrari": "#E8002D",
    "Red Bull Racing": "#3671C6",
    "Mercedes": "#27F4D2",
    "Aston Martin": "#229971",
    "Alpine": "#00A1E8",
    "Williams": "#1868DB",
    "Racing Bulls": "#6692FF",
    "RB": "#6692FF",
    "AlphaTauri": "#5E8FAA",
    "Haas F1 Team": "#B6BABD",
    "Kick Sauber": "#52E252",
    "Alfa Romeo": "#C92D4B",
    "Audi": "#FF2D00",
    "Cadillac": "#C0C0C0",
}

# Pirelli compound official display styling
COMPOUND_COLORS: dict[str, tuple[str, str]] = {
    "SOFT": ("#E8002D", "#FFFFFF"),
    "MEDIUM": ("#FFD318", "#111418"),
    "HARD": ("#F0F2F5", "#111418"),
    "INTERMEDIATE": ("#39B54A", "#FFFFFF"),
    "WET": ("#00AEEF", "#FFFFFF"),
    "UNAVAILABLE": ("#4A5568", "#E6EDF3"),
    "UNKNOWN": ("#4A5568", "#E6EDF3"),
}

# FIA mini-sector segment color codes (OpenF1 standard)
MINI_SECTOR_COLORS: dict[int, tuple[str, str]] = {
    2048: ("#F4C430", "No improvement (Yellow)"),
    2049: ("#2ED573", "Personal best (Green)"),
    2051: ("#B55CFF", "Overall session best (Purple)"),
    2064: ("#5A6577", "Pit lane"),
}


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#").strip()
    if len(cleaned) != 6:
        return (54, 113, 198)
    try:
        return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16))
    except ValueError:
        return (54, 113, 198)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def _relative_luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0


def _color_distance(hex_a: str, hex_b: str) -> float:
    ra, ga, ba = _hex_to_rgb(hex_a)
    rb, gb, bb = _hex_to_rgb(hex_b)
    return ((ra - rb) ** 2 + (ga - gb) ** 2 + (ba - bb) ** 2) ** 0.5


def ensure_dark_bg_readable(hex_color: str, min_luminance: float = 0.17) -> str:
    """Lighten overly dark team colors (e.g., dark navy) so traces stay crisp on dark slate."""
    r, g, b = _hex_to_rgb(hex_color)
    if _relative_luminance(hex_color) >= min_luminance:
        return _rgb_to_hex(r, g, b)
    h, l, s = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
    l = max(l, 0.56)
    s = max(s, 0.55)
    nr, ng, nb = colorsys.hls_to_rgb(h, l, s)
    return _rgb_to_hex(int(nr * 255), int(ng * 255), int(nb * 255))


def normalize_team_color(team_colour: str | None, team_name: str | None = None) -> str:
    """Resolve a clean readable #RRGGBB color from OpenF1 team_colour or team_name."""
    if team_colour:
        cleaned = str(team_colour).strip().lstrip("#")
        if len(cleaned) == 6:
            try:
                int(cleaned, 16)
                return ensure_dark_bg_readable(f"#{cleaned.upper()}")
            except ValueError:
                pass
    if team_name:
        for key, color in TEAM_FALLBACK_COLORS.items():
            if key.lower() in team_name.lower():
                return ensure_dark_bg_readable(color)
    return "#3671C6"


def resolve_driver_pair_colors(
    driver_a_name: str,
    driver_a_colour: str | None,
    driver_a_team: str | None,
    driver_b_name: str,
    driver_b_colour: str | None,
    driver_b_team: str | None,
) -> dict[str, str]:
    """Return high-contrast colors for a driver pair.

    Uses authentic constructor colors when drivers are on different teams. When comparing
    teammates (or teams with visually similar colors), assigns Driver B a high-contrast
    secondary engineering trace color so overlapping telemetry lines remain unambiguous.
    """
    col_a = normalize_team_color(driver_a_colour, driver_a_team)
    col_b = normalize_team_color(driver_b_colour, driver_b_team)

    if _color_distance(col_a, col_b) < 85.0:
        # Pick a high-contrast engineering secondary color that stands out from Driver A
        candidates = ["#00D2FF", "#FFD166", "#FF4D8D", "#A8FF60", "#FFFFFF"]
        col_b = max(candidates, key=lambda c: _color_distance(col_a, c))

    return {
        driver_a_name: col_a,
        driver_b_name: col_b,
    }
