"""Generate a fully simulated robot-policy evaluation dataset.

IMPORTANT: Every trial in this project is simulated. No real robot,
simulator run, employer, client, or laboratory data is used. Policy,
task, and condition effects are assumptions written into this generator
so that experiment-analysis methods (confidence intervals, A/B-style
comparisons, failure-mode breakdowns) can be demonstrated end to end.
Nothing here measures any real robot or model.

Usage:
    python -m src.generate_data [--trials-per-cell 50] [--seed 42]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ["baseline_imitation", "vla_zero_shot", "vla_recovery"]
TASKS = ["pick_and_place", "stack_blocks", "open_drawer", "pour_water"]
CONDITIONS = ["nominal", "object_shift", "clutter", "lighting_change"]

# Log-odds assumptions of the generator (not measurements).
TASK_BASE_LOGIT = {
    "pick_and_place": 1.10,
    "stack_blocks": 0.35,
    "open_drawer": 0.55,
    "pour_water": 0.00,
}
POLICY_LOGIT = {"baseline_imitation": 0.0, "vla_zero_shot": 0.35, "vla_recovery": 0.75}
CONDITION_LOGIT = {
    "nominal": 0.0,
    "object_shift": -0.85,
    "clutter": -0.65,
    "lighting_change": -0.45,
}
# Recovery behaviour is assumed to help most under distribution shift;
# the zero-shot VLA is assumed to be extra sensitive to lighting.
INTERACTION_LOGIT = {
    ("vla_recovery", "object_shift"): 0.45,
    ("vla_recovery", "clutter"): 0.30,
    ("vla_zero_shot", "lighting_change"): -0.25,
}

TASK_MEDIAN_TIME_S = {
    "pick_and_place": 18.0,
    "stack_blocks": 32.0,
    "open_drawer": 24.0,
    "pour_water": 28.0,
}
POLICY_TIME_FACTOR = {"baseline_imitation": 1.0, "vla_zero_shot": 0.92, "vla_recovery": 1.08}
POLICY_LATENCY_MS = {"baseline_imitation": 85.0, "vla_zero_shot": 140.0, "vla_recovery": 155.0}

FAILURE_MODES = [
    "grasp_miss",
    "slip_drop",
    "collision",
    "timeout",
    "wrong_object",
    "placement_error",
]
# Failure-mode mix conditional on failure, by condition (rows sum to 1).
FAILURE_MIX = {
    "nominal": [0.24, 0.20, 0.10, 0.12, 0.08, 0.26],
    "object_shift": [0.38, 0.16, 0.10, 0.12, 0.10, 0.14],
    "clutter": [0.20, 0.14, 0.30, 0.14, 0.12, 0.10],
    "lighting_change": [0.30, 0.16, 0.12, 0.12, 0.18, 0.12],
}

DATA_DICTIONARY = {
    "trial_id": "Synthetic ID (T0001, ...). Not a real experiment.",
    "policy": "Simulated policy variant: baseline_imitation, vla_zero_shot, or vla_recovery.",
    "task": "Simulated manipulation task (pick_and_place, stack_blocks, open_drawer, pour_water).",
    "condition": "Evaluation condition: nominal, object_shift, clutter, or lighting_change.",
    "success": "Target: 1 = task completed, 0 = failed.",
    "failure_mode": "'none' on success; otherwise one of six simulated failure modes.",
    "completion_time_s": "Simulated seconds until success or termination.",
    "control_latency_ms": "Simulated mean control-loop latency in milliseconds.",
    "interventions": "Simulated count of human interventions during the trial.",
    "path_length_m": "Simulated end-effector path length in metres.",
    "object_displacement_cm": "Simulated object displacement from its nominal pose, in cm.",
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_trials(trials_per_cell: int = 50, seed: int = 42) -> pd.DataFrame:
    """Return a balanced simulated trial table.

    The design is a full factorial: 3 policies x 4 tasks x 4 conditions,
    with ``trials_per_cell`` trials in every cell (2,400 by default), so
    policy comparisons are not confounded by task or condition mix.
    Success is drawn from a hand-written logistic function; see the
    module docstring for why the resulting effect sizes are assumptions.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for policy in POLICIES:
        for task in TASKS:
            for condition in CONDITIONS:
                logit = (
                    TASK_BASE_LOGIT[task]
                    + POLICY_LOGIT[policy]
                    + CONDITION_LOGIT[condition]
                    + INTERACTION_LOGIT.get((policy, condition), 0.0)
                )
                p_success = float(_sigmoid(np.array([logit]))[0])
                n = trials_per_cell
                success = (rng.random(n) < p_success).astype(int)

                failure_mode = np.array(["none"] * n, dtype=object)
                failed = success == 0
                if failed.any():
                    failure_mode[failed] = rng.choice(
                        FAILURE_MODES, size=int(failed.sum()), p=FAILURE_MIX[condition]
                    )

                median_time = TASK_MEDIAN_TIME_S[task] * POLICY_TIME_FACTOR[policy]
                completion_time = rng.lognormal(mean=np.log(median_time), sigma=0.35, size=n)
                completion_time = completion_time * np.where(failed, 1.35, 1.0)

                latency = np.clip(
                    rng.normal(POLICY_LATENCY_MS[policy], 18.0, n), 30.0, None
                )
                intervention_lambda = (
                    0.15
                    + (0.0 if condition == "nominal" else 0.35)
                    + np.where(failed, 0.8, 0.0)
                    - (0.25 if policy == "vla_recovery" else 0.0)
                )
                interventions = rng.poisson(np.clip(intervention_lambda, 0.02, None))
                displacement_mean = 6.0 if condition == "object_shift" else 1.0
                displacement = np.abs(rng.normal(displacement_mean, 1.5, n))

                rows.append(
                    pd.DataFrame(
                        {
                            "policy": policy,
                            "task": task,
                            "condition": condition,
                            "success": success,
                            "failure_mode": failure_mode,
                            "completion_time_s": np.round(completion_time, 2),
                            "control_latency_ms": np.round(latency, 1),
                            "interventions": interventions.astype(int),
                            "path_length_m": np.round(
                                rng.lognormal(mean=np.log(1.6), sigma=0.3, size=n)
                                * np.where(failed, 1.25, 1.0),
                                3,
                            ),
                            "object_displacement_cm": np.round(displacement, 2),
                        }
                    )
                )

    df = pd.concat(rows, ignore_index=True)
    # Shuffle so trial order carries no design information, then assign IDs.
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df.insert(0, "trial_id", [f"T{i + 1:04d}" for i in range(len(df))])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials-per-cell", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/trials.csv"))
    args = parser.parse_args()

    df = generate_trials(trials_per_cell=args.trials_per_cell, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} simulated trials to {args.out} "
          f"(overall success rate {df['success'].mean():.3f})")


if __name__ == "__main__":
    main()
