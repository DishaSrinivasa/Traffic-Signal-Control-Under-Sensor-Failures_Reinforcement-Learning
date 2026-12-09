"""
Evaluation: runs a controller for one episode under a specific failure condition.
Returns per-approach fairness metrics and overall performance.
"""

import numpy as np
from src.intersection_env import TrafficEnv, APPROACH_OF_LANE
from src.failure_model import apply_failures, draw_persistent_mask
from src.controllers import FixedTimeController, StandardDQNController, FailureAwareDQNController


def eval_episode(
    ctrl,
    ctrl_type: str,     # "fixed" | "standard" | "impute" | "fa_dqn"
    demand: str,
    failure_rate: float,
    failure_pattern: str,
    seed: int,
) -> dict:
    env = TrafficEnv(demand=demand, seed=seed + 9999)
    rng = np.random.default_rng(seed + 7777)
    persistent_mask = None
    if failure_pattern == "persistent" and failure_rate > 0:
        persistent_mask = draw_persistent_mask(failure_rate, rng)

    obs_full = env.reset()
    if hasattr(ctrl, "reset"):
        ctrl.reset()

    total_wait = 0.0
    total_r = 0.0
    per_approach_wait = np.zeros(4)
    step_counts = 0
    queue_sum = np.zeros(8)
    total_departed = 0

    done = False
    while not done:
        obs, avail = apply_failures(obs_full, failure_pattern, failure_rate, rng, persistent_mask)

        if ctrl_type == "fixed":
            a = ctrl.act(obs)
        elif ctrl_type == "standard":
            a = ctrl.act(obs, avail, impute=False)
        elif ctrl_type == "impute":
            a = ctrl.act(obs, avail, impute=True)
        elif ctrl_type == "fa_dqn":
            a = ctrl.act(obs, avail)
        else:
            raise ValueError(ctrl_type)

        obs_full, r, done, info = env.step(a)
        total_r += r
        total_wait += info["step_wait"]
        q = np.array(info["queues"], dtype=float)
        queue_sum += q
        # per-approach waiting: sum queues of lanes belonging to approach
        for lane in range(8):
            per_approach_wait[APPROACH_OF_LANE[lane]] += q[lane]
        step_counts += 1
        total_departed += info["total_departed"]

    mean_wait_per_step = total_wait / max(step_counts, 1)
    mean_queue = queue_sum / max(step_counts, 1)
    per_approach_mean = per_approach_wait / max(step_counts, 1)

    worst = per_approach_mean.max()
    best = per_approach_mean.min()
    fairness_ratio = worst / max(best, 1e-6)

    return {
        "mean_wait": mean_wait_per_step,
        "mean_queue": mean_queue.mean(),
        "throughput": total_departed,
        "reward": total_r,
        "per_approach_wait": per_approach_mean,
        "worst_approach_wait": worst,
        "fairness_ratio": fairness_ratio,
    }


def run_all_conditions(
    standard_ctrl,
    fa_ctrl,
    demand: str,
    seeds: list,
    failure_rates: list,
    failure_patterns: list,
    verbose: bool = True,
):
    """Run all controllers × failure conditions × seeds and aggregate."""
    fixed = FixedTimeController()
    results = {}

    total = len(failure_rates) * len(failure_patterns) * len(seeds) * 4
    done_count = 0

    for pattern in failure_patterns:
        for rate in failure_rates:
            key = (pattern, rate)
            bucket = {c: [] for c in ["fixed", "standard", "impute", "fa_dqn"]}

            for seed in seeds:
                for cname, ctrl, ctype in [
                    ("fixed", fixed, "fixed"),
                    ("standard", standard_ctrl, "standard"),
                    ("impute", standard_ctrl, "impute"),
                    ("fa_dqn", fa_ctrl, "fa_dqn"),
                ]:
                    r = eval_episode(ctrl, ctype, demand, rate, pattern, seed)
                    bucket[cname].append(r)
                    done_count += 1
                    if verbose:
                        print(f"  [{done_count}/{total}] {pattern} rate={rate} seed={seed} {cname}: wait={r['mean_wait']:.1f}")

            # aggregate
            agg = {}
            for cname, runs in bucket.items():
                for metric in runs[0].keys():
                    if isinstance(runs[0][metric], np.ndarray):
                        vals = np.array([r[metric] for r in runs])
                        agg.setdefault(cname, {})[metric + "_mean"] = vals.mean(0)
                        agg.setdefault(cname, {})[metric + "_std"] = vals.std(0)
                    else:
                        vals = [r[metric] for r in runs]
                        agg.setdefault(cname, {})[metric + "_mean"] = np.mean(vals)
                        agg.setdefault(cname, {})[metric + "_std"] = np.std(vals)
            results[key] = agg

    return results
