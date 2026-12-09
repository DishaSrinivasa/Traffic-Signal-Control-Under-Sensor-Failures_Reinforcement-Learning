"""
Self-contained 4-way intersection environment.
No SUMO dependency — vehicles arrive by Poisson process, queue up, and
depart when their approach has a green phase.

State vector (per lane, 4 approaches × 2 lanes each = 8 lanes):
  [current_phase, min_green_satisfied, density_l0..l7, queue_l0..l7]  (18 dims)

Actions: select one of 4 phases (0-3).
  Phase 0: N-S straight/right
  Phase 1: E-W straight/right
  Phase 2: N-S left
  Phase 3: E-W left

Reward: -sum(waiting_time) across all vehicles this step (ground truth).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict

PHASE_NAMES = ["N-S thru", "E-W thru", "N-S left", "E-W left"]
# Which lanes (0-7) get green for each phase
#  Lanes: 0=N-thru, 1=N-left, 2=S-thru, 3=S-left,
#         4=E-thru, 5=E-left, 6=W-thru, 7=W-left
PHASE_LANES = {
    0: [0, 2],   # N-S through
    1: [4, 6],   # E-W through
    2: [1, 3],   # N-S left
    3: [5, 7],   # E-W left
}

LANE_NAMES = ["N-thru", "N-left", "S-thru", "S-left",
              "E-thru", "E-left", "W-thru", "W-left"]
APPROACH_OF_LANE = [0, 0, 1, 1, 2, 2, 3, 3]  # N, N, S, S, E, E, W, W

MAX_QUEUE = 20       # max vehicles per lane (capacity)
LANE_LENGTH = 100.0  # metres
MIN_GREEN = 5        # steps before phase can change


@dataclass
class Vehicle:
    arrival_step: int
    wait: int = 0


class TrafficEnv:
    def __init__(
        self,
        demand: str = "balanced",   # "balanced" | "asymmetric"
        step_duration: float = 5.0, # seconds per step
        seed: Optional[int] = None,
        yellow_steps: int = 1,
    ):
        self.demand = demand
        self.step_duration = step_duration
        self.yellow_steps = yellow_steps
        self.rng = np.random.default_rng(seed)
        self.n_lanes = 8
        self.n_phases = 4
        self._set_arrival_rates()
        self.reset()

    # ------------------------------------------------------------------ #
    def _set_arrival_rates(self):
        """Vehicles per step per lane (Poisson)."""
        if self.demand == "balanced":
            # ~0.3 veh/step on all approaches
            self.arrival_rates = np.array([0.30, 0.10, 0.30, 0.10,
                                           0.30, 0.10, 0.30, 0.10])
        elif self.demand == "real":
            # Real NYC DOT counts — segment 15540 (Beach St, Staten Island)
            from src.data_loader import fetch_arrival_rates
            self.arrival_rates = fetch_arrival_rates(self.step_duration)
        else:  # asymmetric: N-S heavy, E-W light
            self.arrival_rates = np.array([0.55, 0.15, 0.55, 0.15,
                                           0.10, 0.03, 0.10, 0.03])

    def reset(self) -> np.ndarray:
        self.step_num = 0
        self.current_phase = 0
        self.phase_timer = 0        # steps current phase has been active
        self.in_yellow = False
        self.yellow_timer = 0
        self.pending_phase = 0
        # queues[lane] = list of Vehicle
        self.queues: List[List[Vehicle]] = [[] for _ in range(self.n_lanes)]
        self.total_departed = 0
        self.cumulative_wait = 0.0
        return self._obs()

    # ------------------------------------------------------------------ #
    def step(self, action: int):
        """
        Returns: obs, reward, done, info
        done is True after 3600 steps (5 h sim / 5 s step).
        """
        # --- phase transition logic ---
        if self.in_yellow:
            self.yellow_timer += 1
            if self.yellow_timer >= self.yellow_steps:
                self.current_phase = self.pending_phase
                self.phase_timer = 0
                self.in_yellow = False
        else:
            if action != self.current_phase and self.phase_timer >= MIN_GREEN:
                self.in_yellow = True
                self.yellow_timer = 0
                self.pending_phase = action
            else:
                self.phase_timer += 1

        # --- arrivals ---
        for lane in range(self.n_lanes):
            n_arr = self.rng.poisson(self.arrival_rates[lane])
            for _ in range(n_arr):
                if len(self.queues[lane]) < MAX_QUEUE:
                    self.queues[lane].append(Vehicle(self.step_num))

        # --- departures: green lanes clear ~2 vehicles/step ---
        if not self.in_yellow:
            green = PHASE_LANES[self.current_phase]
            for lane in green:
                depart = min(2, len(self.queues[lane]))
                for _ in range(depart):
                    v = self.queues[lane].pop(0)
                    self.total_departed += 1

        # --- waiting time accumulation ---
        step_wait = 0.0
        for lane in range(self.n_lanes):
            for v in self.queues[lane]:
                v.wait += 1
                step_wait += v.wait * self.step_duration
        self.cumulative_wait += step_wait

        reward = -step_wait / 1000.0   # scale

        self.step_num += 1
        done = self.step_num >= 3600

        info = {
            "step": self.step_num,
            "current_phase": self.current_phase,
            "queues": [len(q) for q in self.queues],
            "step_wait": step_wait,
            "total_departed": self.total_departed,
        }
        return self._obs(), reward, done, info

    # ------------------------------------------------------------------ #
    def _obs(self) -> np.ndarray:
        """Return full (unfailed) observation."""
        min_green_flag = float(self.phase_timer >= MIN_GREEN and not self.in_yellow)
        densities = np.array([len(q) / MAX_QUEUE for q in self.queues])
        queues = np.array([len(q) / MAX_QUEUE for q in self.queues])
        return np.concatenate([[self.current_phase / self.n_phases,
                                 min_green_flag],
                                densities, queues])

    @property
    def obs_dim(self) -> int:
        return 2 + 2 * self.n_lanes   # 18

    @property
    def action_space(self) -> int:
        return self.n_phases
