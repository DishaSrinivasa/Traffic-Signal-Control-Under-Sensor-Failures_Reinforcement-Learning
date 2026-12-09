"""
Failure model: applies per-detector failures to observations.

Detectors correspond to lanes 0-7. Each lane has a density + queue reading.
Phase and min-green flag (obs indices 0-1) are never masked.

Two patterns:
  intermittent: each detector fails independently each step with prob=rate
  persistent:   a random subset (expected size = rate * n_lanes) fails
                for the entire episode
"""

import numpy as np
from typing import Optional

N_LANES = 8
OBS_PHASE = 0
OBS_MIN_GREEN = 1
OBS_DENSITY_START = 2
OBS_QUEUE_START = 10   # 2 + 8 = 10


def _lane_indices(lane: int):
    """Return obs vector indices for density and queue of a lane."""
    return [OBS_DENSITY_START + lane, OBS_QUEUE_START + lane]


def apply_failures(
    obs: np.ndarray,
    pattern: str,         # "intermittent" | "persistent"
    rate: float,
    rng: np.random.Generator,
    persistent_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        masked_obs  — obs with failed detector values zeroed
        avail       — float array of shape (n_lanes,): 1=ok, 0=failed
    """
    obs = obs.copy()
    avail = np.ones(N_LANES, dtype=np.float32)

    if rate == 0.0:
        return obs, avail

    if pattern == "intermittent":
        failed = rng.random(N_LANES) < rate
    else:  # persistent — use pre-drawn mask for this episode
        failed = persistent_mask if persistent_mask is not None else np.zeros(N_LANES, bool)

    for lane in range(N_LANES):
        if failed[lane]:
            avail[lane] = 0.0
            for idx in _lane_indices(lane):
                obs[idx] = 0.0

    return obs, avail


def draw_persistent_mask(rate: float, rng: np.random.Generator) -> np.ndarray:
    """Sample a fixed failure mask for one episode."""
    return rng.random(N_LANES) < rate


def augment_obs(obs: np.ndarray, avail: np.ndarray) -> np.ndarray:
    """Concatenate availability flags to obs for failure-aware agent."""
    return np.concatenate([obs, avail])
