"""Evaluation metrics appropriate to an imbalanced credit problem.

At roughly 11.6% prevalence, accuracy is close to meaningless: predicting "no
default" for everyone scores about 88%. The previous training script reported
accuracy and ROC-AUC on a single random split. This module reports the metrics
that distinguish a useful model from a useless one at this base rate - average
precision, KS, Brier and explicit calibration diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, probability: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation between the good and bad score distributions.

    The standard scorecard discrimination measure; reported alongside AUC
    because it is what credit risk teams benchmark against.
    """
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, probability)
    return float(np.max(true_positive_rate - false_positive_rate))


def calibration_table(
    y_true: np.ndarray, probability: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    """Decile table of predicted versus observed default rate.

    Quantile bins rather than equal-width bins, because a weighted or
    concentrated score distribution leaves most equal-width bins empty.
    """
    y_true = np.asarray(y_true, dtype=float)
    probability = np.asarray(probability, dtype=float)

    quantiles = np.quantile(probability, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(quantiles)
    if edges.size < 2:
        edges = np.array([probability.min(), probability.max() + 1e-9])

    assignments = np.clip(np.digitize(probability, edges[1:-1], right=False), 0, edges.size - 2)

    rows: list[dict[str, float]] = []
    for index in range(edges.size - 1):
        mask = assignments == index
        count = int(mask.sum())
        if count == 0:
            continue
        rows.append(
            {
                "bin": index,
                "count": count,
                "mean_predicted": float(probability[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
                "absolute_gap": float(abs(probability[mask].mean() - y_true[mask].mean())),
            }
        )
    return rows


def expected_calibration_error(table: list[dict[str, float]]) -> float:
    """Count-weighted mean absolute gap between predicted and observed risk."""
    total = sum(row["count"] for row in table)
    if total == 0:
        return 0.0
    return float(sum(row["absolute_gap"] * row["count"] for row in table) / total)


@dataclass
class Evaluation:
    """Everything needed to judge a candidate model at a given threshold."""

    threshold: float
    ranking: dict[str, float]
    calibration: dict[str, float]
    decision: dict[str, float]
    calibration_table: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "ranking": self.ranking,
            "calibration": self.calibration,
            "decision": self.decision,
            "calibration_table": self.calibration_table,
        }

    def summary_line(self) -> str:
        return (
            f"AP={self.ranking['average_precision']:.4f} "
            f"AUC={self.ranking['roc_auc']:.4f} "
            f"KS={self.ranking['ks']:.4f} "
            f"Brier={self.calibration['brier']:.4f} "
            f"ECE={self.calibration['expected_calibration_error']:.4f} "
            f"P@t={self.decision['precision']:.3f} "
            f"R@t={self.decision['recall']:.3f}"
        )


def evaluate(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float = 0.5,
    n_bins: int = 10,
) -> Evaluation:
    """Compute ranking, calibration and decision metrics in one pass."""
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    prediction = (probability >= threshold).astype(int)

    table = calibration_table(y_true, probability, n_bins=n_bins)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()

    ranking = {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "ks": ks_statistic(y_true, probability),
    }
    calibration = {
        "brier": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "observed_rate": float(y_true.mean()),
        "mean_predicted": float(probability.mean()),
        # Positive means the model overstates absolute risk.
        "calibration_in_the_large": float(probability.mean() - y_true.mean()),
        "expected_calibration_error": expected_calibration_error(table),
    }
    decision = {
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "predicted_positive_rate": float(prediction.mean()),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }

    return Evaluation(
        threshold=float(threshold),
        ranking=ranking,
        calibration=calibration,
        decision=decision,
        calibration_table=table,
    )
