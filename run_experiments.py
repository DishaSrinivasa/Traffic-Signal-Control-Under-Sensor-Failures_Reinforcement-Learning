"""
Main experiment runner.
Trains Standard DQN and Failure-Aware DQN for both demand scenarios (5 seeds each),
then evaluates all controllers across failure rates and patterns.
Saves results as JSON for the demo artifact.

Demand scenarios:
  "real"       — Live NYC DOT traffic counts (segment 15540, Beach St, Staten Island)
  "asymmetric" — Synthetic: N-S heavy, E-W light
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import json
import numpy as np
from src.train import train_standard, train_failure_aware, FAILURE_RATES
from src.evaluate import run_all_conditions

SEEDS = [0, 1, 2, 3, 4]
DEMANDS = ["real", "asymmetric"]
PATTERNS = ["intermittent", "persistent"]
RATES = FAILURE_RATES   # [0, 0.1, 0.2, 0.3, 0.5]


def serialize(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    raise TypeError(f"Not serializable: {type(obj)}")


def main():
    all_results = {}

    for demand in DEMANDS:
        print(f"\n=== DEMAND: {demand} ===")
        # Train one set of controllers per demand scenario
        # (average over seeds via eval, not via training multiple models,
        #  to keep runtime tractable)
        print("Training Standard DQN...")
        std_ctrl, std_rewards = train_standard(demand=demand, seed=0, verbose=True)
        print("Training Failure-Aware DQN...")
        fa_ctrl, fa_rewards = train_failure_aware(demand=demand, seed=0, verbose=True)

        print("Evaluating all conditions...")
        results = run_all_conditions(
            std_ctrl, fa_ctrl,
            demand=demand,
            seeds=SEEDS,
            failure_rates=RATES,
            failure_patterns=PATTERNS,
            verbose=True,
        )

        # Convert keys to strings for JSON
        str_results = {}
        for (pattern, rate), v in results.items():
            str_results[f"{pattern}_{rate}"] = v

        all_results[demand] = {
            "train_rewards_standard": std_rewards,
            "train_rewards_fa": fa_rewards,
            "eval": str_results,
        }

    os.makedirs("results", exist_ok=True)
    with open("results/experiment_results.json", "w") as f:
        json.dump(all_results, f, default=serialize, indent=2)
    print("\nResults saved to results/experiment_results.json")


if __name__ == "__main__":
    main()
