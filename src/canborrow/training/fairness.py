"""Disparate-impact testing.

Excluding a protected attribute from the model does not make the model fair:
correlated features reproduce the effect. The attributes are therefore retained
outside the model matrix (see `canborrow.policy`) purely so that this test can
be run.

The selection-rate ratio screen below is adapted from the US four-fifths
guideline. It is a screening heuristic that flags segments for review, not a
legal safe harbour.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..policy import SELECTION_RATE_RATIO_FLOOR


def _segment_bins(series: pd.Series) -> pd.Series:
    """Bucket continuous attributes; leave categoricals alone."""
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 12:
        return pd.cut(
            series,
            # 60 is the civil-service retirement age in Nigeria.
            bins=[-np.inf, 25, 35, 45, 55, 60, np.inf],
            labels=["<25", "25-34", "35-44", "45-54", "55-59", "60+"],
        ).astype(str)
    return series.astype(str)


def segment_report(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    attributes: pd.DataFrame,
    min_segment_size: int = 50,
) -> dict[str, Any]:
    """Approval rate, error rates and the four-fifths screen per segment."""
    y_true = np.asarray(y_true, dtype=int)
    declined = (np.asarray(probability, dtype=float) >= threshold).astype(int)

    report: dict[str, Any] = {}
    for column in attributes.columns:
        groups = _segment_bins(attributes[column])
        rows: list[dict[str, Any]] = []
        for value, mask in groups.groupby(groups).groups.items():
            index = np.asarray(list(mask), dtype=int)
            if index.size < min_segment_size:
                continue
            segment_declined = declined[index]
            segment_actual = y_true[index]
            positives = int(segment_actual.sum())
            negatives = int(segment_actual.size - positives)
            rows.append(
                {
                    "segment": str(value),
                    "count": int(index.size),
                    "approval_rate": float(1.0 - segment_declined.mean()),
                    "observed_default_rate": float(segment_actual.mean()),
                    "mean_predicted": float(np.asarray(probability)[index].mean()),
                    # Equal-opportunity style diagnostics: do the model's
                    # mistakes fall unevenly across segments?
                    "true_positive_rate": (
                        float(segment_declined[segment_actual == 1].mean()) if positives else None
                    ),
                    "false_positive_rate": (
                        float(segment_declined[segment_actual == 0].mean()) if negatives else None
                    ),
                }
            )

        if not rows:
            continue

        best = max(row["approval_rate"] for row in rows)
        for row in rows:
            row["selection_rate_ratio"] = round(row["approval_rate"] / best, 4) if best else None
            row["flagged"] = bool(
                row["selection_rate_ratio"] is not None
                and row["selection_rate_ratio"] < SELECTION_RATE_RATIO_FLOOR
            )

        report[column] = {
            "segments": sorted(rows, key=lambda row: row["segment"]),
            "min_selection_rate_ratio": round(
                min(row["selection_rate_ratio"] or 1.0 for row in rows), 4
            ),
            "flagged_segments": [row["segment"] for row in rows if row["flagged"]],
        }

    flagged = {
        name: entry["flagged_segments"]
        for name, entry in report.items()
        if entry["flagged_segments"]
    }
    return {
        "threshold": float(threshold),
        "selection_rate_ratio_floor": SELECTION_RATE_RATIO_FLOOR,
        "attributes": report,
        "flagged": flagged,
        "status": "review_required" if flagged else "no_flags",
    }
