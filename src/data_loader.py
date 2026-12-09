"""
Real traffic data loader — NYC DOT Automated Traffic Volume Counts.
Source: data.cityofnewyork.us, dataset btm5-ppia
Segment 15540 (Beach Street, Staten Island) — all 4 directions available.

Converts hourly vehicle counts to per-lane Poisson arrival rates (veh/step)
for use in TrafficEnv with demand="real".
"""

import numpy as np
import urllib.request
import csv
import io

# Module-level cache — fetch once per process, reuse for all 200 eval conditions
_cached: np.ndarray | None = None


NYC_DOT_URL = (
    "https://data.cityofnewyork.us/resource/btm5-ppia.csv"
    "?$limit=200&segmentid=15540"
)

# Peak hours to average over (AM + PM peaks)
PEAK_COLS = ["_8_00_9_00am", "_4_00_5_00pm"]

# Through / left-turn split (standard urban ~75/25)
THRU_SPLIT = 0.75
LEFT_SPLIT = 0.25

# Lane order: N-thru, N-left, S-thru, S-left, E-thru, E-left, W-thru, W-left
# Corresponding directions in NYC data
_LANE_DIR   = ["NB", "NB", "SB", "SB", "EB", "EB", "WB", "WB"]
_LANE_SPLIT = [THRU_SPLIT, LEFT_SPLIT] * 4


def fetch_arrival_rates(step_duration: float = 5.0) -> np.ndarray:
    """
    Download NYC DOT counts for segment 15540 and return an 8-element array
    of Poisson arrival rates (vehicles per simulation step, one per lane).

    Result is cached after the first call — the API is only hit once per run.
    Falls back to hardcoded values if the network is unavailable.
    """
    global _cached
    if _cached is not None:
        return _cached
    try:
        with urllib.request.urlopen(NYC_DOT_URL, timeout=10) as resp:
            text = resp.read().decode("utf-8")
        rates = _parse_csv(text, step_duration)
        print(f"[data_loader] Fetched real NYC traffic data — "
              f"rates: {np.round(rates, 4)}")
        _cached = rates
        return rates
    except Exception as exc:
        print(f"[data_loader] Network unavailable ({exc}), using cached rates.")
        _cached = _cached_rates(step_duration)
        return _cached


def _parse_csv(text: str, step_duration: float) -> np.ndarray:
    reader = csv.DictReader(io.StringIO(text))
    dir_counts: dict = {}
    for row in reader:
        d = row.get("direction", "")
        if d not in ("NB", "SB", "EB", "WB"):
            continue
        vals = []
        for col in PEAK_COLS:
            try:
                vals.append(float(row.get(col) or 0))
            except ValueError:
                pass
        if d not in dir_counts:
            dir_counts[d] = []
        dir_counts[d].extend(vals)

    # veh/hr -> veh/step
    step_rates = {
        d: (sum(v) / len(v)) / 3600 * step_duration
        for d, v in dir_counts.items()
        if v
    }

    return np.array([
        step_rates[d] * split
        for d, split in zip(_LANE_DIR, _LANE_SPLIT)
    ])


def _cached_rates(step_duration: float) -> np.ndarray:
    """
    Pre-computed from segment 15540 peak-hour averages (AM 8-9am, PM 4-5pm).
    NB=90.6, SB=158.6, EB=126.1, WB=169.0 veh/hr (at step_duration=5s).
    """
    base = np.array([90.6, 90.6, 158.6, 158.6, 126.1, 126.1, 169.0, 169.0])
    splits = np.array(_LANE_SPLIT)
    return base / 3600 * step_duration * splits
