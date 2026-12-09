"""
Training loops for StandardDQN and FailureAwareDQN.
"""

import numpy as np
from src.intersection_env import TrafficEnv
from src.failure_model import apply_failures, draw_persistent_mask
from src.controllers import StandardDQNController, FailureAwareDQNController

FAILURE_RATES = [0.0, 0.1, 0.2, 0.3, 0.5]
TRAIN_EPISODES = 300


def train_standard(demand: str = "balanced", seed: int = 0, verbose: bool = False):
    env = TrafficEnv(demand=demand, seed=seed)
    ctrl = StandardDQNController(env.obs_dim, seed=seed)
    rng = np.random.default_rng(seed)
    rewards = []

    for ep in range(TRAIN_EPISODES):
        obs = env.reset()
        total_r = 0.0
        done = False
        ctrl.reset()
        while not done:
            a = ctrl.act(obs)
            obs2, r, done, _ = env.step(a)
            ctrl.push(obs, a, r, obs2, done)
            ctrl.update()
            obs = obs2
            total_r += r
        rewards.append(total_r)
        if verbose and ep % 50 == 0:
            print(f"  [Standard] ep {ep:3d}  R={total_r:.1f}")

    ctrl.set_greedy()
    return ctrl, rewards


def train_failure_aware(demand: str = "balanced", seed: int = 0, verbose: bool = False):
    env = TrafficEnv(demand=demand, seed=seed)
    ctrl = FailureAwareDQNController(env.obs_dim, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    rewards = []

    for ep in range(TRAIN_EPISODES):
        # sample failure condition for this episode
        ep_rate = rng.uniform(0.0, 0.5)
        ep_pattern = rng.choice(["intermittent", "persistent"])
        persistent_mask = draw_persistent_mask(ep_rate, rng) if ep_pattern == "persistent" else None

        obs_full = env.reset()
        obs, avail = apply_failures(obs_full, ep_pattern, ep_rate, rng, persistent_mask)
        total_r = 0.0
        done = False
        ctrl.reset()
        while not done:
            a = ctrl.act(obs, avail)
            obs2_full, r, done, _ = env.step(a)
            if ep_pattern == "persistent":
                pm2 = persistent_mask
            else:
                pm2 = None
            obs2, avail2 = apply_failures(obs2_full, ep_pattern, ep_rate, rng, pm2)
            ctrl.push(obs, a, r, obs2, done, avail, avail2)
            ctrl.update()
            obs, avail = obs2, avail2
            total_r += r
        rewards.append(total_r)
        if verbose and ep % 50 == 0:
            print(f"  [FA-DQN]   ep {ep:3d}  R={total_r:.1f}")

    ctrl.set_greedy()
    return ctrl, rewards
