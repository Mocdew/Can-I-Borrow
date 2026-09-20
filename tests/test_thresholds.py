"""Decision policy: threshold selection and risk tiers."""

from __future__ import annotations

import numpy as np
import pytest

from canborrow.metrics import evaluate, ks_statistic
from canborrow.thresholds import (
    ThresholdPolicy,
    build_policy,
    cost_optimal_threshold,
    threshold_sweep,
    tier_edges_from_prevalence,
)


@pytest.fixture
def separable_scores():
    rng = np.random.default_rng(7)
    y = np.concatenate([np.zeros(900, dtype=int), np.ones(100, dtype=int)])
    probability = np.concatenate(
        [rng.beta(2, 18, 900), rng.beta(6, 6, 100)]
    ).clip(0.001, 0.999)
    return y, probability


def test_sweep_confusion_counts_are_consistent(separable_scores):
    y, probability = separable_scores
    for row in threshold_sweep(y, probability, grid=[0.1, 0.3, 0.5, 0.9]):
        total = (
            row["true_positive"]
            + row["true_negative"]
            + row["false_positive"]
            + row["false_negative"]
        )
        assert total == y.size
        assert row["true_positive"] + row["false_negative"] == int(y.sum())


def test_sweep_matches_a_naive_recomputation(separable_scores):
    y, probability = separable_scores
    for row in threshold_sweep(y, probability, grid=[0.05, 0.25, 0.6]):
        predicted = (probability >= row["threshold"]).astype(int)
        assert row["true_positive"] == int(((predicted == 1) & (y == 1)).sum())
        assert row["false_positive"] == int(((predicted == 1) & (y == 0)).sum())


def test_asymmetric_costs_lower_the_threshold(separable_scores):
    """Expensive false negatives should buy recall by declining more."""
    y, probability = separable_scores
    balanced, _, _ = cost_optimal_threshold(y, probability, 1.0, 1.0)
    fn_expensive, _, _ = cost_optimal_threshold(y, probability, 1.0, 20.0)
    assert fn_expensive < balanced


def test_cost_optimal_threshold_is_actually_optimal(separable_scores):
    y, probability = separable_scores
    grid = np.round(np.arange(0.05, 0.95, 0.05), 3)
    best, cost, _ = cost_optimal_threshold(y, probability, 1.0, 10.0, grid=grid)

    costs = []
    for threshold in grid:
        predicted = (probability >= threshold).astype(int)
        false_positive = int(((predicted == 1) & (y == 0)).sum())
        false_negative = int(((predicted == 0) & (y == 1)).sum())
        costs.append(false_positive * 1.0 + false_negative * 10.0)
    assert best == pytest.approx(grid[int(np.argmin(costs))])
    assert cost == pytest.approx(min(costs) / y.size)


def test_tier_edges_scale_with_prevalence():
    """The old fixed 0.25/0.50/0.70 cutoffs encoded an assumption about
    prevalence that stopped holding once the scores were calibrated."""
    low = tier_edges_from_prevalence(0.05)
    high = tier_edges_from_prevalence(0.20)
    assert low == (0.025, 0.05, 0.10)
    assert all(a < b for a, b in zip(low, high, strict=True))


def test_tier_assignment_is_monotone():
    policy = ThresholdPolicy(
        threshold=0.2,
        tier_edges=(0.058, 0.116, 0.232),
        prevalence=0.116,
        false_positive_cost=1.0,
        false_negative_cost=10.0,
        expected_cost_per_applicant=0.1,
        selection_rule="test",
    )
    assert policy.tier_for(0.01)[0] == "Low Risk"
    assert policy.tier_for(0.09)[0] == "Moderate Risk"
    assert policy.tier_for(0.20)[0] == "Elevated Risk"
    assert policy.tier_for(0.90)[0] == "Critical Risk"

    tiers = [policy.tier_for(p)[0] for p in np.linspace(0, 1, 50)]
    order = ["Low Risk", "Moderate Risk", "Elevated Risk", "Critical Risk"]
    indices = [order.index(tier) for tier in tiers]
    assert indices == sorted(indices)


def test_policy_round_trips_through_json(separable_scores):
    y, probability = separable_scores
    policy, _ = build_policy(y, probability)
    restored = ThresholdPolicy.from_dict(policy.to_dict())
    assert restored.threshold == policy.threshold
    assert restored.tier_edges == policy.tier_edges


def test_ks_is_zero_for_a_useless_score():
    y = np.array([0, 1] * 200)
    assert ks_statistic(y, np.full(400, 0.5)) == pytest.approx(0.0, abs=1e-9)


def test_evaluate_reports_calibration_gap(separable_scores):
    y, probability = separable_scores
    result = evaluate(y, probability, threshold=0.3)
    assert result.ranking["roc_auc"] > 0.8
    assert result.calibration["observed_rate"] == pytest.approx(0.1)
    assert 0.0 <= result.calibration["expected_calibration_error"] <= 1.0
    assert result.decision["true_positive"] + result.decision["false_negative"] == int(y.sum())
