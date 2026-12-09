"""
All four controllers:
  FixedTimeController   – cycles phases on a fixed schedule
  StandardDQN           – DQN trained on complete data, evaluated with/without imputation
  FailureAwareDQN       – DQN trained with random masking; obs augmented with avail flags
"""

import numpy as np
from src.dqn_agent import DQNAgent
from src.failure_model import augment_obs


class FixedTimeController:
    """Cycles phases 0→1→2→3 every fixed_duration steps."""
    def __init__(self, fixed_duration: int = 15):
        self.fixed_duration = fixed_duration
        self.phase = 0
        self.timer = 0

    def reset(self):
        self.phase = 0
        self.timer = 0

    def act(self, obs, avail=None):
        self.timer += 1
        if self.timer >= self.fixed_duration:
            self.phase = (self.phase + 1) % 4
            self.timer = 0
        return self.phase


class StandardDQNController:
    """
    Standard DQN. At test time, optionally imputes failed lanes with
    last-known value (last-value imputation).
    """
    def __init__(self, obs_dim: int, n_actions: int = 4, seed: int = 0):
        self.agent = DQNAgent(obs_dim, n_actions, seed=seed)
        self.last_obs = None
        self.obs_dim = obs_dim

    def reset(self):
        self.last_obs = None

    def act(self, obs: np.ndarray, avail: np.ndarray = None, impute: bool = False) -> int:
        if impute and avail is not None and self.last_obs is not None:
            # Last-value imputation: replace failed lanes with last known value
            from src.failure_model import OBS_DENSITY_START, OBS_QUEUE_START
            obs = obs.copy()
            for lane in range(len(avail)):
                if avail[lane] == 0.0:
                    obs[OBS_DENSITY_START + lane] = self.last_obs[OBS_DENSITY_START + lane]
                    obs[OBS_QUEUE_START + lane] = self.last_obs[OBS_QUEUE_START + lane]
        if avail is None or np.all(avail == 1.0):
            self.last_obs = obs.copy()
        else:
            if self.last_obs is None:
                self.last_obs = obs.copy()
            else:
                # update only available lanes
                from src.failure_model import OBS_DENSITY_START, OBS_QUEUE_START
                for lane in range(len(avail)):
                    if avail[lane] == 1.0:
                        self.last_obs[OBS_DENSITY_START + lane] = obs[OBS_DENSITY_START + lane]
                        self.last_obs[OBS_QUEUE_START + lane] = obs[OBS_QUEUE_START + lane]
        return self.agent.act(obs)

    def push(self, s, a, r, s2, done):
        self.agent.push(s, a, r, s2, done)

    def update(self):
        return self.agent.update()

    def set_greedy(self):
        self.agent.eps = 0.0


class FailureAwareDQNController:
    """
    Failure-aware DQN. obs is augmented with per-lane availability flags.
    Trained with randomly sampled failure rate and pattern each episode.
    """
    def __init__(self, obs_dim: int, n_actions: int = 4, seed: int = 0):
        aug_dim = obs_dim + 8   # append 8 avail flags
        self.agent = DQNAgent(aug_dim, n_actions, seed=seed)
        self.obs_dim = obs_dim

    def reset(self):
        pass

    def act(self, obs: np.ndarray, avail: np.ndarray = None, impute: bool = False) -> int:
        if avail is None:
            avail = np.ones(8, dtype=np.float32)
        aug = augment_obs(obs, avail)
        return self.agent.act(aug)

    def push(self, s, a, r, s2, done, avail_s=None, avail_s2=None):
        if avail_s is None:
            avail_s = np.ones(8, dtype=np.float32)
        if avail_s2 is None:
            avail_s2 = np.ones(8, dtype=np.float32)
        aug_s = augment_obs(s, avail_s)
        aug_s2 = augment_obs(s2, avail_s2)
        self.agent.push(aug_s, a, r, aug_s2, done)

    def update(self):
        return self.agent.update()

    def set_greedy(self):
        self.agent.eps = 0.0
