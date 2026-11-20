"""Serving-side scoring.

Responsibilities, in order: validate, build the model frame, score with the
calibrated model, apply the versioned decision policy, attribute the score, and
compute the affordability ratios shown to the user.

What changed from the previous implementation:

* Missing or malformed input is rejected instead of silently defaulted.
* The probability returned is calibrated, so the percentage shown to a user is
  an actual estimate of default risk.
* The decision comes from a versioned threshold, not from sklearn's 0.5.
* Explanations are exact attributions from the model, not hand-written rules.
* Asking for a model that is unavailable raises, rather than returning another
  model's predictions under the requested model's name.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import bundle as bundle_module
from . import features as feature_module
from . import monitoring
from .explain import Attributor
from .schema import ValidatedRecord, validate_many, validate_record

LOGGER = logging.getLogger(__name__)

DISPLAY_NAMES = {
    "lightgbm": "LightGBM",
    "logistic_regression": "Logistic Regression",
}

#: Where the probability sits relative to the portfolio base rate, per tier.
#: Tier edges are 0.5x, 1x and 2x the base rate (see config).
TIER_RISK_TEXT: dict[str, str] = {
    "Low Risk": "Default risk is below half the portfolio base rate.",
    "Moderate Risk": "Default risk is between half and one times the portfolio base rate.",
    "Elevated Risk": "Default risk is between one and two times the portfolio base rate.",
    "Critical Risk": "Default risk is at least twice the portfolio base rate.",
}

#: Headline and decision sentence for each verdict.
VERDICT_TEXT: dict[str, str] = {
    "Loan Approved": "It is below the decision threshold.",
    "Conditional Approval": "It is below the decision threshold; standard pricing applies.",
    "High Risk - Review Required": (
        "It is at or above the decision threshold; secondary underwriting review is "
        "recommended before an offer is made."
    ),
    "Loan Declined": "It is at or above the decision threshold.",
}


def verdict_for(tier: str, decision: int) -> tuple[str, str]:
    """Headline verdict and description for a scored applicant.

    The threshold decision comes first and the tier only refines the wording.
    Deriving the verdict from the tier alone let it contradict the decision:
    the cost-selected threshold (about 0.085) sits inside the "Moderate Risk"
    band, so an applicant at 9% was shown "Conditional Approval" while batch
    scoring of the same record reported a decline.
    """
    if decision:
        verdict = "Loan Declined" if tier == "Critical Risk" else "High Risk - Review Required"
    else:
        verdict = "Loan Approved" if tier == "Low Risk" else "Conditional Approval"
    return verdict, f"{TIER_RISK_TEXT[tier]} {VERDICT_TEXT[verdict]}"


class UnknownModelError(KeyError):
    """Raised when a caller requests a model that is not loaded.

    Deliberately not a fallback. The old `get_model` quietly substituted
    logistic regression for an unavailable LightGBM and still labelled the
    response "LightGBM", which made the model switcher a silent no-op.
    """


@dataclass
class ScoredBatchSummary:
    total: int
    safe_count: int
    default_count: int
    default_rate: float


class LoanDefaultPredictor:
    """Loads model bundles once and scores against them."""

    def __init__(self, version: str = "latest", models: Iterable[str] | None = None) -> None:
        self.version = bundle_module.resolve_version(version)
        names = list(models) if models else bundle_module.available_models(self.version)
        if not names:
            raise FileNotFoundError(
                f"No model bundles found for version {self.version}. "
                "Run `python -m canborrow.training.train`."
            )

        self.bundles: dict[str, bundle_module.ModelBundle] = {}
        self.attributors: dict[str, Attributor] = {}
        for name in names:
            loaded = bundle_module.load_bundle(name, self.version)
            self.bundles[name] = loaded
            try:
                # Built once: constructing an attributor per request would
                # dominate latency.
                self.attributors[name] = Attributor(loaded.base_pipeline)
            except TypeError as exc:
                LOGGER.warning("No attribution available for %s: %s", name, exc)

        self.manifest = bundle_module.read_manifest(self.version)

    # ---------------------------------------------------------------- helpers

    @property
    def model_names(self) -> list[str]:
        return sorted(self.bundles)

    def get_bundle(self, model_key: str) -> bundle_module.ModelBundle:
        try:
            return self.bundles[model_key]
        except KeyError as exc:
            raise UnknownModelError(
                f"Model {model_key!r} is not available. Loaded: {', '.join(self.model_names)}"
            ) from exc

    def model_info(self, model_key: str) -> dict[str, Any]:
        selected = self.get_bundle(model_key)
        importance = selected.metrics.get("global_importance", {})
        total = sum(importance.values()) or 1.0
        return {
            **selected.summary(),
            "type": type(selected.base_pipeline[-1]).__name__,
            "is_pipeline": True,
            "attribution_method": (
                "TreeSHAP (exact)" if model_key == "lightgbm" else "linear contribution (exact)"
            ),
            # Mean |attribution| per attribute, comparable across model families
            # in a way that split counts and raw coefficients are not.
            "weights": {
                name: {
                    "score": round(float(value), 6),
                    "percentage": round(float(value) / total * 100.0, 2),
                    "impact": "Mean absolute contribution to the log-odds of default",
                }
                for name, value in importance.items()
            },
            "test_metrics": selected.metrics.get("test", {}),
            "policy": selected.policy.to_dict(),
            # Surfaced so the UI can show the disparate-impact screen next to
            # the performance numbers rather than burying it in the manifest.
            "fairness": self.manifest.get("models", {}).get(model_key, {}).get("fairness", {}),
        }

    # ------------------------------------------------------------- prediction

    def _score_frame(
        self, model_key: str, records: list[ValidatedRecord]
    ) -> tuple[bundle_module.ModelBundle, pd.DataFrame, np.ndarray]:
        selected = self.get_bundle(model_key)
        frame = feature_module.to_model_frame([record.features for record in records])
        probabilities = selected.predict_proba(frame)
        return selected, frame, probabilities

    def predict_single(
        self, data: dict[str, Any], model_key: str, top_factors: int = 6
    ) -> dict[str, Any]:
        """Score one applicant. Raises `ValidationError` on a bad payload."""
        record = validate_record(data)
        selected, frame, probabilities = self._score_frame(model_key, [record])
        probability = float(probabilities[0])

        tier, colour = selected.policy.tier_for(probability)
        decision = selected.policy.decide(probability)
        verdict, verdict_description = verdict_for(tier, decision)

        contributions: list[dict[str, Any]] = []
        attributor = self.attributors.get(model_key)
        if attributor is not None:
            contributions = [
                item.to_dict() for item in attributor.explain(frame, top_n=top_factors)[0]
            ]

        engineered = selected.base_pipeline.named_steps["engineer"].transform(frame).iloc[0]
        financial = {
            "estimated_monthly_payment": round(float(engineered["MonthlyPayment"]), 2),
            "monthly_income": round(float(record.features["Income"]) / 12.0, 2),
            "payment_to_income_ratio": round(float(engineered["PaymentToIncome"]) * 100.0, 1),
            "loan_to_income_ratio": round(float(engineered["LoanToIncome"]) * 100.0, 1),
            "dti_ratio": round(float(record.features["DTIRatio"]) * 100.0, 1),
            "residual_monthly_income": round(float(engineered["ResidualMonthlyIncome"]), 2),
        }

        result = {
            "model_used": selected.display_name,
            "model_key": selected.name,
            "model_version": selected.version,
            "prediction": decision,
            "default_probability": round(probability * 100.0, 2),
            "safe_probability": round((1.0 - probability) * 100.0, 2),
            "risk_tier": tier,
            "risk_color": colour,
            "verdict": verdict,
            "verdict_desc": verdict_description,
            "financial_metrics": financial,
            # Retained for the existing UI; now populated from real attributions.
            "key_factors": [
                {
                    "type": "negative" if item["direction"] == "increases" else "positive",
                    "text": item["text"],
                }
                for item in contributions
            ],
            "reason_codes": contributions,
            "decision_policy": {
                "threshold": selected.policy.threshold,
                "tier_edges": list(selected.policy.tier_edges),
                "portfolio_base_rate": round(selected.policy.prevalence * 100.0, 2),
                "selection_rule": selected.policy.selection_rule,
            },
            "calibration": {
                "method": selected.calibration_method,
                "note": (
                    "Probabilities are calibrated on a held-out slice; tiers are multiples "
                    "of the portfolio base rate."
                ),
            },
            "explanation_note": (
                "Contributions are additive in the model log-odds. They describe the "
                "model, not causation."
            ),
            "monitoring_attributes_received": sorted(record.monitoring),
        }

        monitoring.log_scores(
            [
                {
                    "model": selected.name,
                    "model_version": selected.version,
                    "probability": probability,
                    "decision": decision,
                    "features": record.features,
                    # Retained separately so fairness testing is possible; these
                    # never entered the model matrix.
                    "monitoring": record.monitoring,
                }
            ]
        )
        return result

    def predict_batch(
        self, records_list: list[dict[str, Any]], model_key: str
    ) -> dict[str, Any]:
        """Score many applicants.

        Invalid rows are reported with their original index rather than dropped
        or coerced, and the batch is scored in one vectorized pass instead of
        concatenating one DataFrame per record.
        """
        valid, failures = validate_many(records_list)
        if not valid:
            return {
                "model_used": DISPLAY_NAMES.get(model_key, model_key),
                "count": 0,
                "summary": {
                    "total": 0,
                    "safe_count": 0,
                    "default_count": 0,
                    "default_rate": 0.0,
                },
                "results": [],
                "rejected": failures,
                "rejected_count": len(failures),
            }

        selected, frame, probabilities = self._score_frame(model_key, valid)
        decisions = (probabilities >= selected.policy.threshold).astype(int)

        results = []
        for index, record in enumerate(valid):
            probability = float(probabilities[index])
            tier, colour = selected.policy.tier_for(probability)
            results.append(
                {
                    "id": record.record_id or f"REC-{index + 1:04d}",
                    "age": record.features["Age"],
                    "income": record.features["Income"],
                    "loan_amount": record.features["LoanAmount"],
                    "credit_score": record.features["CreditScore"],
                    "interest_rate": record.features["InterestRate"],
                    "education": record.features["Education"],
                    "prediction": int(decisions[index]),
                    "status": "Default Risk" if decisions[index] else "Safe / Approved",
                    "default_prob": round(probability * 100.0, 2),
                    "safe_prob": round((1.0 - probability) * 100.0, 2),
                    "risk_tier": tier,
                    "risk_color": colour,
                }
            )

        default_count = int(decisions.sum())
        monitoring.log_scores(
            [
                {
                    "model": selected.name,
                    "model_version": selected.version,
                    "probability": float(probabilities[index]),
                    "decision": int(decisions[index]),
                    "features": record.features,
                    "monitoring": record.monitoring,
                }
                for index, record in enumerate(valid)
            ]
        )

        return {
            "model_used": selected.display_name,
            "model_key": selected.name,
            "model_version": selected.version,
            "count": len(results),
            "summary": {
                "total": len(results),
                "safe_count": len(results) - default_count,
                "default_count": default_count,
                "default_rate": round(default_count / len(results) * 100.0, 1),
                "mean_default_probability": round(float(probabilities.mean()) * 100.0, 2),
                "portfolio_base_rate": round(selected.policy.prevalence * 100.0, 2),
            },
            "results": results,
            "rejected": failures,
            "rejected_count": len(failures),
        }

    def drift(self, limit: int = 5000, model_key: str | None = None) -> dict[str, Any]:
        """Compare recent scored traffic against the training distribution."""
        selected = self.get_bundle(model_key or self.model_names[0])
        recent = monitoring.read_recent_scores(limit=limit)
        return monitoring.drift_report(selected.reference, recent)

    def health(self) -> dict[str, Any]:
        """Liveness plus an actual scoring check on a canary record.

        A health endpoint that only reports "loaded" cannot detect an artifact
        that deserializes but fails on the first prediction.
        """
        canary = {
            "Age": 40,
            "Income": 6_000_000.0,
            "LoanAmount": 1_500_000.0,
            "CreditScore": 680,
            "MonthsEmployed": 60,
            "NumCreditLines": 2,
            "InterestRate": 28.0,
            "LoanTerm": 12,
            "DTIRatio": 0.25,
            "Education": "HND/Bachelor's",
            "EmploymentType": "Salaried (Private)",
            "LoanPurpose": "Rent",
            "HasMortgage": "No",
            "HasCoSigner": "No",
        }
        checks: dict[str, Any] = {}
        healthy = True
        for name in self.model_names:
            try:
                probability = self.predict_single(canary, name)["default_probability"]
                checks[name] = {"ok": True, "canary_probability": probability}
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                healthy = False
                checks[name] = {"ok": False, "error": str(exc)}
        return {
            "status": "ok" if healthy else "degraded",
            "model_version": self.version,
            "models": checks,
        }
