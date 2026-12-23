"""Exploratory analysis of the simulated robot-policy trials.

All data are simulated (see src/generate_data.py). Charts and tables
describe the synthetic sample only.

Usage:
    python -m src.eda [--data data/trials.csv] [--outdir outputs]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.generate_data import CONDITIONS, FAILURE_MODES, POLICIES, TASKS

POLICY_LABELS = {
    "baseline_imitation": "Baseline imitation",
    "vla_zero_shot": "VLA zero-shot",
    "vla_recovery": "VLA + recovery",
}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def success_rate_by(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Trials, successes, success rate, and Wilson 95% CI per group."""
    grouped = df.groupby(column)["success"].agg(["sum", "count"])
    rows = []
    for name, row in grouped.iterrows():
        lo, hi = wilson_interval(int(row["sum"]), int(row["count"]))
        rows.append(
            {
                column: name,
                "trials": int(row["count"]),
                "successes": int(row["sum"]),
                "success_rate": row["sum"] / row["count"],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def failure_mode_share(df: pd.DataFrame) -> pd.DataFrame:
    """Share of each failure mode among failed trials, by policy."""
    failed = df[df["success"] == 0]
    counts = pd.crosstab(failed["policy"], failed["failure_mode"])
    for mode in FAILURE_MODES:
        if mode not in counts.columns:
            counts[mode] = 0
    counts = counts.reindex(index=POLICIES, columns=FAILURE_MODES).fillna(0)
    return counts.div(counts.sum(axis=1), axis=0)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def chart_success_by_policy(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    table = success_rate_by(df, "policy").set_index("policy").reindex(POLICIES)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    labels = [POLICY_LABELS[p] for p in POLICIES]
    rates = table["success_rate"].to_numpy()
    err = [rates - table["ci_low"].to_numpy(), table["ci_high"].to_numpy() - rates]
    ax.bar(labels, rates, yerr=err, capsize=5, color=["#7f8c8d", "#4e79a7", "#59a14f"])
    for i, (rate, n) in enumerate(zip(rates, table["trials"])):
        ax.text(i, rate + 0.03, f"{rate:.1%}\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Success rate (Wilson 95% CI)")
    ax.set_title("Simulated success rate by policy")
    _save(fig, outdir / "success_by_policy.png")
    return table.reset_index()


def chart_success_heatmap(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    pivot = (
        df.groupby(["policy", "condition"])["success"]
        .mean()
        .unstack()
        .reindex(index=POLICIES, columns=CONDITIONS)
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    image = ax.imshow(pivot.to_numpy(), vmin=0, vmax=1, cmap="YlGnBu")
    ax.set_xticks(range(len(CONDITIONS)), [c.replace("_", "\n") for c in CONDITIONS])
    ax.set_yticks(range(len(POLICIES)), [POLICY_LABELS[p] for p in POLICIES])
    for i in range(len(POLICIES)):
        for j in range(len(CONDITIONS)):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.0%}", ha="center", va="center",
                    color="white" if value > 0.62 else "black", fontsize=10)
    ax.set_title("Simulated success rate: policy x condition")
    fig.colorbar(image, ax=ax, label="Success rate")
    _save(fig, outdir / "success_policy_condition_heatmap.png")
    return pivot


def chart_failure_modes(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    share = failure_mode_share(df)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bottom = [0.0] * len(POLICIES)
    for mode in FAILURE_MODES:
        values = share[mode].to_numpy()
        ax.bar([POLICY_LABELS[p] for p in POLICIES], values, bottom=bottom, label=mode)
        bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of failed trials")
    ax.set_title("Failure-mode mix among failures (simulated)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    _save(fig, outdir / "failure_mode_mix.png")
    return share


def chart_latency(df: pd.DataFrame, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = [df.loc[df["policy"] == p, "control_latency_ms"] for p in POLICIES]
    ax.boxplot(data, tick_labels=[POLICY_LABELS[p] for p in POLICIES], showfliers=False)
    ax.set_ylabel("Control latency (ms)")
    ax.set_title("Simulated control latency by policy")
    _save(fig, outdir / "latency_by_policy.png")


def chart_success_by_task(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    table = success_rate_by(df, "task").set_index("task").reindex(TASKS)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    rates = table["success_rate"].to_numpy()
    err = [rates - table["ci_low"].to_numpy(), table["ci_high"].to_numpy() - rates]
    ax.bar([t.replace("_", " ") for t in TASKS], rates, yerr=err, capsize=5, color="#4e79a7")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Success rate (Wilson 95% CI)")
    ax.set_title("Simulated success rate by task (all policies pooled)")
    _save(fig, outdir / "success_by_task.png")
    return table.reset_index()


def write_summary(df: pd.DataFrame, outdir: Path) -> Path:
    by_policy = success_rate_by(df, "policy").set_index("policy").reindex(POLICIES)
    by_condition = success_rate_by(df, "condition").set_index("condition").reindex(CONDITIONS)
    by_task = success_rate_by(df, "task").set_index("task").reindex(TASKS)
    share = failure_mode_share(df)

    def table(frame: pd.DataFrame, index_name: str) -> str:
        lines = [f"| {index_name} | Trials | Success rate | Wilson 95% CI |",
                 "| --- | ---: | ---: | --- |"]
        for name, row in frame.iterrows():
            lines.append(
                f"| {name} | {int(row['trials'])} | {row['success_rate']:.3f} | "
                f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] |"
            )
        return "\n".join(lines)

    lines = [
        "# EDA summary (simulated trials)",
        "",
        "> All trials are simulated; no real robot was run. Rates describe",
        "> the synthetic sample generated by `src/generate_data.py` (seed 42).",
        "",
        f"Total trials: {len(df)}; overall success rate: {df['success'].mean():.3f}.",
        "",
        "## By policy",
        "",
        table(by_policy, "Policy"),
        "",
        "## By condition",
        "",
        table(by_condition, "Condition"),
        "",
        "## By task",
        "",
        table(by_task, "Task"),
        "",
        "## Failure-mode share among failures",
        "",
        "| Policy | " + " | ".join(FAILURE_MODES) + " |",
        "| --- | " + " | ".join(["---:"] * len(FAILURE_MODES)) + " |",
    ]
    for policy in POLICIES:
        lines.append(
            f"| {policy} | " + " | ".join(f"{share.loc[policy, m]:.3f}" for m in FAILURE_MODES) + " |"
        )
    lines += [
        "",
        "## Timing and latency (medians)",
        "",
        "| Policy | Completion time, success (s) | Completion time, failure (s) | Latency (ms) | Interventions/trial |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICIES:
        sub = df[df["policy"] == policy]
        lines.append(
            f"| {policy} | {sub.loc[sub['success'] == 1, 'completion_time_s'].median():.1f} | "
            f"{sub.loc[sub['success'] == 0, 'completion_time_s'].median():.1f} | "
            f"{sub['control_latency_ms'].median():.0f} | {sub['interventions'].mean():.2f} |"
        )
    path = outdir / "eda_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    return path


def run_eda(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    chart_success_by_policy(df, outdir)
    chart_success_heatmap(df, outdir)
    chart_failure_modes(df, outdir)
    chart_latency(df, outdir)
    chart_success_by_task(df, outdir)
    write_summary(df, outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/trials.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_eda(pd.read_csv(args.data), args.outdir)


if __name__ == "__main__":
    main()
