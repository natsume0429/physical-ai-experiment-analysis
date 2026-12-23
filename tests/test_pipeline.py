"""Tests for simulated trial generation, EDA helpers, and statistics."""

import pandas as pd
import pytest

from src.analyze import adjusted_logistic_regression, two_proportion_test
from src.eda import failure_mode_share, success_rate_by, wilson_interval
from src.generate_data import (
    CONDITIONS,
    DATA_DICTIONARY,
    POLICIES,
    TASKS,
    generate_trials,
)


@pytest.fixture(scope="module")
def trials() -> pd.DataFrame:
    return generate_trials(trials_per_cell=20, seed=7)


def test_balanced_factorial_design(trials):
    assert len(trials) == 20 * len(POLICIES) * len(TASKS) * len(CONDITIONS)
    counts = trials.groupby(["policy", "task", "condition"]).size()
    assert (counts == 20).all()
    assert set(trials.columns) == set(DATA_DICTIONARY)
    assert trials["trial_id"].is_unique


def test_no_missing_and_binary_target(trials):
    assert trials.isna().sum().sum() == 0
    assert set(trials["success"].unique()) == {0, 1}
    assert 0.2 < trials["success"].mean() < 0.9


def test_failure_mode_consistent_with_success(trials):
    assert (trials.loc[trials["success"] == 1, "failure_mode"] == "none").all()
    assert (trials.loc[trials["success"] == 0, "failure_mode"] != "none").all()


def test_generation_is_reproducible():
    a = generate_trials(trials_per_cell=5, seed=123)
    b = generate_trials(trials_per_cell=5, seed=123)
    pd.testing.assert_frame_equal(a, b)


def test_value_ranges(trials):
    assert (trials["completion_time_s"] > 0).all()
    assert (trials["control_latency_ms"] >= 30).all()
    assert (trials["interventions"] >= 0).all()


def test_wilson_interval_properties():
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    lo_small, hi_small = wilson_interval(5, 10)
    assert (hi_small - lo_small) > (hi - lo)  # smaller n, wider interval
    assert wilson_interval(0, 0) == (0.0, 0.0)


def test_eda_helpers(trials):
    by_policy = success_rate_by(trials, "policy")
    assert by_policy["trials"].sum() == len(trials)
    assert by_policy["success_rate"].between(0, 1).all()
    assert (by_policy["ci_low"] <= by_policy["success_rate"]).all()
    assert (by_policy["success_rate"] <= by_policy["ci_high"]).all()

    share = failure_mode_share(trials)
    assert share.sum(axis=1).tolist() == pytest.approx([1.0] * len(POLICIES))


def test_two_proportion_test_recovers_baked_in_effect(trials):
    result = two_proportion_test(trials, "vla_recovery", "baseline_imitation")
    # The generator assumes a positive recovery effect.
    assert result["difference"] > 0
    assert result["odds_ratio"] > 1
    assert 0.0 <= result["p_value"] <= 1.0
    lo, hi = result["difference_ci95"]
    assert lo < result["difference"] < hi


def test_adjusted_logistic_regression(trials):
    adjusted = adjusted_logistic_regression(trials, seed=7, n_bootstrap=50)
    assert "policy_vla_recovery" in adjusted
    assert "policy_vla_zero_shot" in adjusted
    for values in adjusted.values():
        lo, hi = values["odds_ratio_ci95"]
        assert 0 < lo <= hi
    assert adjusted["policy_vla_recovery"]["odds_ratio"] > 1
