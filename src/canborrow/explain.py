"""Exact per-prediction attributions.

Both model families here support exact additive attribution without the `shap`
package:

* LightGBM computes TreeSHAP internally via ``predict(..., pred_contrib=True)``.
* For a linear model on standardized inputs, the contribution of feature *j* is
  exactly ``coef[j] * x_scaled[j]``; no approximation is involved.

Avoiding the dependency keeps explanation inside the request budget and removes
a background-sampling step that would otherwise have to be reproduced exactly
between training and serving.

Attributions are additive in the model's raw (log-odds) output space. They are
not causal effects and not probability-point changes, and the API labels them
accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import reason_codes
from .features import NOMINAL_FEATURES


@dataclass(frozen=True)
class Contribution:
    """One feature's signed push on the raw score."""

    feature: str
    value: float | str
    effect: float
    code: str
    text: str

    @property
    def increases_risk(self) -> bool:
        return self.effect > 0

    def to_dict(self) -> dict:
        return {
            "feature": self.feature,
            "value": self.value,
            "effect": round(float(self.effect), 6),
            "direction": "increases" if self.increases_risk else "reduces",
            "code": self.code,
            "text": self.text,
        }


def _base_feature(name: str) -> str:
    """Collapse a one-hot column back to the attribute it came from."""
    for nominal in NOMINAL_FEATURES:
        if name == nominal or name.startswith(f"{nominal}_"):
            return nominal
    return name


class Attributor:
    """Computes signed contributions for a fitted base pipeline.

    Constructed once at process start and reused; building it per request would
    dominate latency.
    """

    def __init__(self, pipeline: Pipeline) -> None:
        self.preprocessor = pipeline[:-1]
        self.estimator = pipeline[-1]
        self.feature_names = [str(name) for name in self.preprocessor.get_feature_names_out()]
        self.base_names = [_base_feature(name) for name in self.feature_names]

        booster = getattr(self.estimator, "booster_", None)
        if booster is not None:
            self.kind = "tree"
            self._booster = booster
        elif hasattr(self.estimator, "coef_"):
            self.kind = "linear"
            self._coefficients = np.asarray(self.estimator.coef_).reshape(-1)
        else:
            raise TypeError(
                f"No exact attribution available for {type(self.estimator).__name__}"
            )

    def raw_contributions(self, frame: pd.DataFrame) -> np.ndarray:
        """Signed contribution per encoded column, shape (n_rows, n_features)."""
        transformed = np.asarray(self.preprocessor.transform(frame), dtype=float)
        if self.kind == "linear":
            return transformed * self._coefficients[None, :]

        contributions = np.asarray(
            self._booster.predict(transformed, pred_contrib=True), dtype=float
        )
        # LightGBM appends the expected value as a final column; multiclass
        # boosters return one such block per class.
        n_features = transformed.shape[1]
        if contributions.shape[1] != n_features + 1:
            contributions = contributions.reshape(
                transformed.shape[0], -1, n_features + 1
            )[:, -1, :]
        return contributions[:, :n_features]

    def explain(
        self, frame: pd.DataFrame, top_n: int = 6
    ) -> list[list[Contribution]]:
        """Top signed drivers per row, aggregated to the original attributes."""
        contributions = self.raw_contributions(frame)
        engineered = self.preprocessor.named_steps["engineer"].transform(frame)

        results: list[list[Contribution]] = []
        for row_index in range(contributions.shape[0]):
            totals: dict[str, float] = {}
            for column_index, base in enumerate(self.base_names):
                totals[base] = totals.get(base, 0.0) + float(contributions[row_index, column_index])

            ranked = sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
            row: list[Contribution] = []
            for base, effect in ranked[:top_n]:
                if abs(effect) < 1e-9:
                    continue
                code, text = reason_codes.render(base, increases_risk=effect > 0)
                raw_value = (
                    engineered.iloc[row_index][base] if base in engineered.columns else None
                )
                if isinstance(raw_value, (np.floating, float)):
                    raw_value = round(float(raw_value), 4)
                elif isinstance(raw_value, (np.integer, int)):
                    raw_value = int(raw_value)
                elif raw_value is not None:
                    raw_value = str(raw_value)
                row.append(
                    Contribution(
                        feature=base, value=raw_value, effect=effect, code=code, text=text
                    )
                )
            results.append(row)
        return results

    def global_importance(self, frame: pd.DataFrame) -> dict[str, float]:
        """Mean absolute attribution per attribute.

        Replaces the old feature-importance display, which used LightGBM's
        default `importance_type='split'` - a count of how often a feature was
        used in a split, which favours high-cardinality numerics for structural
        reasons and is not comparable to linear coefficients. Mean |attribution|
        is on the same footing for both model families.
        """
        contributions = np.abs(self.raw_contributions(frame))
        totals: dict[str, float] = {}
        for column_index, base in enumerate(self.base_names):
            totals[base] = totals.get(base, 0.0) + float(contributions[:, column_index].mean())
        return dict(sorted(totals.items(), key=lambda item: item[1], reverse=True))
