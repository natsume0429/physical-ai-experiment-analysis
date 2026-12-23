"""Statistical comparison of the simulated policies.

Primary comparison (pre-registered in the README): VLA + recovery vs
baseline imitation, pooled over the balanced task x condition design.
Also reports the zero-shot VLA vs baseline, a chi-square test of
policy x success, a task/condition-adjusted logistic regression with
bootstrap confidence intervals, and latency comparisons.

All data are simulated; p-values describe the synthetic sample only.

Usage:
    python -m src.analyze [--data data/trials.csv] [--outdir outputs]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression

from src.eda import wilson_interval
from src.generate_data import CONDITIONS, POLICIES, TASKS


def two_proportion_test(df: pd.DataFrame, treatment: str, control: str) -> dict:
    """Difference in success rates with CI, z-test, and odds ratio."""
    a = df[df["policy"] == treatment]["success"]
    b = df[df["policy"] == control]["success"]
    n_a, n_b = len(a), len(b)
    p_a, p_b = float(a.mean()), float(b.mean())
    diff = p_a - p_b
    # Unpooled standard error for the confidence interval.
    se_ci = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    # Pooled standard error for the null-hypothesis z-test.
    p_pool = (a.sum() + b.sum()) / (n_a + n_b)
    se_null = math.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_null
    # logsf avoids underflow to exactly 0.0 for very large |z|.
    log10_p = (math.log(2.0) + stats.norm.logsf(abs(z))) / math.log(10.0)
    p_value = float(10.0**log10_p)
    odds_ratio = (p_a / (1 - p_a)) / (p_b / (1 - p_b))
    return {
        "treatment": treatment,
        "control": control,
        "n_treatment": int(n_a),
        "n_control": int(n_b),
        "rate_treatment": p_a,
        "rate_control": p_b,
        "rate_treatment_ci95": list(wilson_interval(int(a.sum()), n_a)),
        "rate_control_ci95": list(wilson_interval(int(b.sum()), n_b)),
        "difference": diff,
        "difference_ci95": [diff - 1.96 * se_ci, diff + 1.96 * se_ci],
        "z_statistic": float(z),
        "p_value": p_value,
        "log10_p_value": float(log10_p),
        "odds_ratio": float(odds_ratio),
        "relative_lift": diff / p_b if p_b else float("nan"),
    }


def _design_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One-hot design with baseline_imitation / pick_and_place / nominal
    as reference levels."""
    dummies = pd.get_dummies(df[["policy", "task", "condition"]], drop_first=False, dtype=float)
    reference = ["policy_baseline_imitation", "task_pick_and_place", "condition_nominal"]
    features = [c for c in dummies.columns if c not in reference]
    return dummies[features], features


def adjusted_logistic_regression(
    df: pd.DataFrame, seed: int = 42, n_bootstrap: int = 500
) -> dict:
    """Logistic regression of success on policy, task, and condition.

    Coefficients are reported as odds ratios; 95% CIs come from a
    nonparametric bootstrap over trials. The design is balanced, so
    adjusted and unadjusted policy effects should be similar — the
    point is to show the adjustment workflow.
    """
    X, features = _design_matrix(df)
    y = df["success"].to_numpy()
    model = LogisticRegression(max_iter=1000, alpha=0.0)  # unpenalised
    model.fit(X, y)
    coef = model.coef_[0]

    rng = np.random.default_rng(seed)
    boot = np.empty((n_bootstrap, len(features)))
    X_values = X.to_numpy()
    for i in range(n_bootstrap):
        idx = rng.integers(0, len(df), len(df))
        if len(np.unique(y[idx])) < 2:
            boot[i] = np.nan
            continue
        m = LogisticRegression(max_iter=1000, alpha=0.0)  # unpenalised
        m.fit(X_values[idx], y[idx])
        boot[i] = m.coef_[0]
    lo = np.nanpercentile(boot, 2.5, axis=0)
    hi = np.nanpercentile(boot, 97.5, axis=0)

    return {
        feature: {
            "log_odds": float(coef[j]),
            "odds_ratio": float(np.exp(coef[j])),
            "odds_ratio_ci95": [float(np.exp(lo[j])), float(np.exp(hi[j]))],
        }
        for j, feature in enumerate(features)
    }


def latency_comparison(df: pd.DataFrame, treatment: str, control: str) -> dict:
    a = df.loc[df["policy"] == treatment, "control_latency_ms"]
    b = df.loc[df["policy"] == control, "control_latency_ms"]
    u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "treatment": treatment,
        "control": control,
        "median_treatment_ms": float(a.median()),
        "median_control_ms": float(b.median()),
        "median_difference_ms": float(a.median() - b.median()),
        "mann_whitney_u": float(u_stat),
        "p_value": float(p_value),
    }


def chart_forest(adjusted: dict, outdir: Path) -> None:
    items = [(k, v) for k, v in adjusted.items() if k.startswith("policy_")]
    labels = [k.replace("policy_", "").replace("_", " ") for k, _ in items]
    ors = np.array([v["odds_ratio"] for _, v in items])
    lo = np.array([v["odds_ratio_ci95"][0] for _, v in items])
    hi = np.array([v["odds_ratio_ci95"][1] for _, v in items])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(items))
    ax.errorbar(ors, y, xerr=[ors - lo, hi - ors], fmt="o", capsize=5, color="#4e79a7")
    ax.axvline(1.0, color="grey", linestyle="--", linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Adjusted odds ratio for success vs baseline imitation (bootstrap 95% CI)")
    ax.set_title("Policy effects adjusted for task and condition (simulated)")
    fig.tight_layout()
    path = outdir / "adjusted_odds_ratios.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def run_analysis(df: pd.DataFrame, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    contingency = pd.crosstab(df["policy"], df["success"]).reindex(POLICIES)
    chi2, chi2_p, dof, _ = stats.chi2_contingency(contingency)
    adjusted = adjusted_logistic_regression(df)

    results = {
        "note": "All trials simulated; no real robot was run.",
        "n_trials": int(len(df)),
        "overall_success_rate": float(df["success"].mean()),
        "primary_comparison": two_proportion_test(df, "vla_recovery", "baseline_imitation"),
        "secondary_comparison": two_proportion_test(df, "vla_zero_shot", "baseline_imitation"),
        "chi_square_policy_x_success": {
            "chi2": float(chi2),
            "degrees_of_freedom": int(dof),
            "p_value": float(chi2_p),
        },
        "adjusted_logistic_regression": adjusted,
        "latency": {
            "vla_recovery_vs_baseline": latency_comparison(
                df, "vla_recovery", "baseline_imitation"
            ),
            "vla_zero_shot_vs_baseline": latency_comparison(
                df, "vla_zero_shot", "baseline_imitation"
            ),
        },
        "success_rate_by_condition": {
            c: float(df.loc[df["condition"] == c, "success"].mean()) for c in CONDITIONS
        },
        "success_rate_by_task": {
            t: float(df.loc[df["task"] == t, "success"].mean()) for t in TASKS
        },
    }
    chart_forest(adjusted, outdir)
    path = outdir / "metrics.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    primary = results["primary_comparison"]
    print(
        f"Primary: vla_recovery {primary['rate_treatment']:.3f} vs baseline "
        f"{primary['rate_control']:.3f}, diff {primary['difference']:+.3f} "
        f"[{primary['difference_ci95'][0]:+.3f}, {primary['difference_ci95'][1]:+.3f}], "
        f"p={primary['p_value']:.3g}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/trials.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_analysis(pd.read_csv(args.data), args.outdir)


if __name__ == "__main__":
    main()
