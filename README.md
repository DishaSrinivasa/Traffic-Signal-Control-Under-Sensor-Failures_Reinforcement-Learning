# Robust Reinforcement Learning for Traffic Signal Control Under Sensor Failures

A Deep Q-Network (DQN) based traffic signal controller that remains robust when intersection sensors fail. Implements and compares four control strategies across a range of sensor failure rates and patterns — with no external RL framework required (pure NumPy).

---

## Project Structure

```
traffic_rl/
├── src/
│   ├── intersection_env.py   # 4-way intersection MDP (no SUMO dependency)
│   ├── failure_model.py      # Sensor failure injection (intermittent & persistent)
│   ├── data_loader.py        # Fetches real NYC DOT traffic counts (segment 15540)
│   ├── dqn_agent.py          # DQN: MLP + replay buffer + Adam, pure NumPy
│   ├── controllers.py        # Four controllers (Fixed-Time, Standard, Impute, FA-DQN)
│   ├── train.py              # Training loops for Standard and Failure-Aware DQN
│   └── evaluate.py           # Evaluation pipeline across all conditions
├── run_experiments.py        # Main script: trains both DQNs, runs all evaluations
├── results/
│   └── experiment_results.json  # Pre-computed results (5 seeds, 2 demand scenarios)
├── demo.html                 # Interactive simulation + performance charts (open in browser)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Running Experiments

To retrain and re-evaluate from scratch (takes ~10–20 minutes):

```bash
python run_experiments.py
```

This trains Standard DQN and Failure-Aware DQN for two demand scenarios (`real`, `asymmetric`), evaluates all four controllers across five failure rates (0–50%) and two failure patterns (intermittent, persistent), and saves results to `results/experiment_results.json`.

Pre-computed results are already included so the demo works without rerunning.

---

## Demo

Open `demo.html` in any browser:

```bash
open demo.html
```

The demo has two sections:
1. **Intersection Simulation** — live animated 4-way intersection showing vehicle queues, signal phases, and sensor failures in real time. Use the speed slider and failure rate/pattern controls.
2. **Performance Charts** — degradation curves from actual experiment results showing how each controller's average wait time changes as sensor failure rate increases.

---

## Controllers

| Controller | Description |
|---|---|
| **Fixed-Time** | Cycles phases 0→1→2→3 every 15 steps, ignores sensors entirely |
| **Standard DQN** | DQN trained on complete observations; no failure handling at test time |
| **Standard DQN + Imputation** | Same trained model; failed sensor readings replaced by last known value |
| **Failure-Aware DQN** | DQN trained with random failure rates/patterns each episode; observation augmented with 8 binary availability flags |

---

## Environment

- **State** (18-dim): current phase (1), min-green flag (1), lane densities (8), lane queues (8)
- **Actions**: 4 signal phases — N/S through, E/W through, N/S left-turn, E/W left-turn
- **Reward**: −total_waiting_time / 1000 per step
- **Failure-Aware state** (26-dim): above + 8 sensor availability flags

Sensor failures affect only the 8 lane observation channels (indices 2–17). Phase and min-green flag are always observed.

---

## Key Findings

- At 50% intermittent failures, Standard DQN degrades by ~122% over baseline; last-value imputation limits this to ~7%.
- Failure-Aware DQN matches or slightly outperforms imputation under intermittent failures.
- Under persistent failures, both DQN approaches degrade; 300 training episodes with NumPy-only training is insufficient for the persistent-failure regime — an identified limitation.
- Fixed-Time, while suboptimal under normal conditions, is failure-immune by design.
