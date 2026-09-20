"""Decision thresholds and risk tiers, as a versioned artifact.

The model score and the lending decision are two different things. The previous
implementation used `model.predict()`, which hardcodes 0.5 - an arbitrary
cutoff at 11.6% prevalence - and bucketed the raw score into tiers at 0.25 /
0.50 / 0.70. Those numbers were applied to scores whose mean sat above 0.40
against an observed default rate of 0.116, so "Moderate Risk" was being shown
to applicants whose real probability of default was in the low single digits.

Here the threshold is chosen on validation data by expected cost, and the tiers
are anchored to the observed base rate. Both are serialized with the model and
versioned separately from the weights, so a policy change does not require a
retrain and a retrain does not silently change policy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import (
    FALSE_NEGATIVE_COST,
    FALSE_POSITIVE_COST,
    TIER_COLORS,
    TIER_NAMES,
    TIER_PREVALENCE_MULTIPLES,
)

DEFAULT_GRID = np.round(np.arange(0.01, 0.991, 0.005), 4)


@dataclass(frozen=True)
class ThresholdPolicy:
    """The decision rule applied to a calibrated probability."""

    threshold: float
    tier_edges: tuple[float, ...]
    prevalence: float
    false_positive_cost: float
    false_negative_cost: float
    expected_cost_per_applicant: float
    selection_rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "tier_edges": list(self.tier_edges),
            "tier_names": list(TIER_NAMES),
            "prevalence": self.prevalence,
            "false_positive_cost": self.false_positive_cost,
            "false_negative_cost": self.false_negative_cost,
            "expected_cost_per_applicant": self.expected_cost_per_applicant,
            "selection_rule": self.selection_rule,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ThresholdPolicy:
        return cls(
            threshold=float(payload["threshold"]),
            tier_edges=tuple(float(edge) for edge in payload["tier_edges"]),
            prevalence=float(payload["prevalence"]),
            false_positive_cost=float(payload.get("false_positive_cost", FALSE_POSITIVE_COST)),
            false_negative_cost=float(payload.get("false_negative_cost", FALSE_NEGATIVE_COST)),
            expected_cost_per_applicant=float(payload.get("expected_cost_per_applicant", 0.0)),
            selection_rule=str(payload.get("selection_rule", "minimum expected cost")),
        )

    def tier_for(self, probability: float) -> tuple[str, str]:
        """Map a calibrated probability to (tier name, UI colour token)."""
        index = int(np.searchsorted(np.asarray(self.tier_edges), probability, side="right"))
        index = min(index, len(TIER_NAMES) - 1)
        return TIER_NAMES[index], TIER_COLORS[index]

    def decide(self, probability: float) -> int:
        return int(probability >= self.threshold)


def threshold_sweep(
    y_true: np.ndarray,
    probability: np.ndarray,
    grid: Sequence[float] = DEFAULT_GRID,
) -> list[dict[str, float]]:
    """Confusion counts and derived rates across a threshold grid.

    Vectorized over the grid: sorting once and walking the cumulative counts is
    O(n log n) rather than O(n * |grid|).
    """
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    positives = int(y_true.sum())
    negatives = int(y_true.size - positives)

    order = np.argsort(probability)
    sorted_probability = probability[order]
    sorted_labels = y_true[order]
    cumulative_positive = np.concatenate([[0], np.cumsum(sorted_labels)])
    cumulative_total = np.arange(sorted_labels.size + 1)

    rows: list[dict[str, float]] = []
    for threshold in grid:
        # Everything at or above `threshold` is predicted positive.
        cut = int(np.searchsorted(sorted_probability, threshold, side="left"))
        false_negative = int(cumulative_positive[cut])
        true_negative = int(cumulative_total[cut] - cumulative_positive[cut])
        true_positive = positives - false_negative
        false_positive = negatives - true_negative

        predicted_positive = true_positive + false_positive
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / positives if positives else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "predicted_positive_rate": predicted_positive / y_true.size,
                "true_negative": true_negative,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_positive": true_positive,
            }
        )
    return rows


def cost_optimal_threshold(
    y_true: np.ndarray,
    probability: np.ndarray,
    false_positive_cost: float = FALSE_POSITIVE_COST,
    false_negative_cost: float = FALSE_NEGATIVE_COST,
    grid: Sequence[float] = DEFAULT_GRID,
) -> tuple[float, float, list[dict[str, float]]]:
    """Pick the threshold minimizing expected cost.

    Returns:
        (threshold, cost per applicant, the full sweep for auditing).
    """
    sweep = threshold_sweep(y_true, probability, grid)
    total = len(np.asarray(y_true))
    costs = np.array(
        [
            row["false_positive"] * false_positive_cost
            + row["false_negative"] * false_negative_cost
            for row in sweep
        ],
        dtype=float,
    )
    best = int(np.argmin(costs))
    return float(sweep[best]["threshold"]), float(costs[best] / max(total, 1)), sweep


def constrained_operating_points(
    sweep: list[dict[str, float]],
    min_precision: float = 0.30,
    min_recall: float = 0.80,
) -> dict[str, dict[str, float] | None]:
    """Alternative policies for review alongside the cost-optimal point."""
    feasible_precision = [row for row in sweep if row["precision"] >= min_precision]
    feasible_recall = [row for row in sweep if row["recall"] >= min_recall]
    return {
        "maximum_f1": max(sweep, key=lambda row: row["f1"]) if sweep else None,
        f"precision_at_least_{min_precision:g}": (
            max(feasible_precision, key=lambda row: row["recall"]) if feasible_precision else None
        ),
        f"recall_at_least_{min_recall:g}": (
            max(feasible_recall, key=lambda row: row["precision"]) if feasible_recall else None
        ),
    }


def tier_edges_from_prevalence(
    prevalence: float, multiples: Sequence[float] = TIER_PREVALENCE_MULTIPLES
) -> tuple[float, ...]:
    """Risk tier boundaries expressed as multiples of the base rate.

    A borrower at half the portfolio default rate is genuinely low risk; one at
    twice the rate is not. Absolute cutoffs like 0.25/0.50/0.70 encode an
    assumption about prevalence that stops holding the moment the portfolio mix
    or the calibration changes.
    """
    return tuple(float(min(prevalence * multiple, 0.999)) for multiple in multiples)


def build_policy(
    y_true: np.ndarray,
    probability: np.ndarray,
    false_positive_cost: float = FALSE_POSITIVE_COST,
    false_negative_cost: float = FALSE_NEGATIVE_COST,
) -> tuple[ThresholdPolicy, list[dict[str, float]]]:
    """Fit the full decision policy on a validation cohort."""
    prevalence = float(np.asarray(y_true, dtype=float).mean())
    threshold, cost, sweep = cost_optimal_threshold(
        y_true, probability, false_positive_cost, false_negative_cost
    )
    policy = ThresholdPolicy(
        threshold=threshold,
        tier_edges=tier_edges_from_prevalence(prevalence),
        prevalence=prevalence,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        expected_cost_per_applicant=cost,
        selection_rule=(
            f"minimum expected cost (FN:FP = {false_negative_cost:g}:{false_positive_cost:g})"
        ),
    )
    return policy, sweep
