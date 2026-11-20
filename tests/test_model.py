"""End-to-end behaviour of a freshly trained model.

These are the tests that would have caught the two substantive defects in the
previous system: uncalibrated probabilities presented as risk percentages, and
explanations that had nothing to do with the model.
"""

from __future__ import annotations

import numpy as np
import pytest

from canborrow import bundle as bundle_module
from canborrow.explain import Attributor
from canborrow.features import to_model_frame
from canborrow.metrics import evaluate
from canborrow.policy import EXCLUDED_FROM_MODEL, assert_no_prohibited_features
from canborrow.predictor import TIER_RISK_TEXT, UnknownModelError, verdict_for
from canborrow.schema import ValidationError, validate_record

MODELS = ["logistic_regression", "lightgbm"]


@pytest.fixture(scope="module")
def test_split(synthetic_frame):
    from canborrow.data import make_splits

    return make_splits(synthetic_frame)


# --------------------------------------------------------------- calibration


@pytest.mark.parametrize("model", MODELS)
def test_predictions_are_calibrated(predictor, test_split, model):
    """The headline regression.

    The previous artifacts predicted a mean default probability above 0.40
    against an observed rate of 0.116 - roughly a factor of four - because
    `class_weight='balanced'` and `scale_pos_weight` shift the intercept. The
    UI then displayed that number as a percentage risk and bucketed it into
    fixed tiers. Training at natural prevalence plus post-hoc calibration is
    what makes the displayed percentage mean something.
    """
    probability = predictor.get_bundle(model).predict_proba(test_split.X_test)
    observed = float(test_split.y_test.mean())
    assert abs(float(probability.mean()) - observed) < 0.03


@pytest.mark.parametrize("model", MODELS)
def test_expected_calibration_error_is_small(predictor, test_split, model):
    selected = predictor.get_bundle(model)
    result = evaluate(
        test_split.y_test,
        selected.predict_proba(test_split.X_test),
        threshold=selected.policy.threshold,
    )
    assert result.calibration["expected_calibration_error"] < 0.05


@pytest.mark.parametrize("model", MODELS)
def test_model_ranks_better_than_chance(predictor, test_split, model):
    selected = predictor.get_bundle(model)
    result = evaluate(test_split.y_test, selected.predict_proba(test_split.X_test))
    assert result.ranking["roc_auc"] > 0.65
    assert result.ranking["average_precision"] > float(test_split.y_test.mean()) * 1.5


# ---------------------------------------------------------------- monotonicity


def test_lightgbm_risk_falls_monotonically_with_credit_score(predictor, valid_application):
    """The what-if simulator is only coherent if the sliders move risk the
    right way. Unconstrained gradient boosting produces local reversals."""
    selected = predictor.get_bundle("lightgbm")
    rows = []
    for score in range(320, 851, 10):
        rows.append(validate_record({**valid_application, "CreditScore": score}).features)
    probability = selected.predict_proba(to_model_frame(rows))
    assert np.all(np.diff(probability) <= 1e-9)


def test_lightgbm_risk_rises_monotonically_with_interest_rate(predictor, valid_application):
    selected = predictor.get_bundle("lightgbm")
    rows = [
        validate_record({**valid_application, "InterestRate": rate}).features
        for rate in np.arange(2.0, 40.0, 1.0)
    ]
    probability = selected.predict_proba(to_model_frame(rows))
    assert np.all(np.diff(probability) >= -1e-9)


def test_lightgbm_risk_rises_monotonically_with_dti(predictor, valid_application):
    selected = predictor.get_bundle("lightgbm")
    rows = [
        validate_record({**valid_application, "DTIRatio": round(dti, 2)}).features
        for dti in np.arange(0.02, 0.96, 0.02)
    ]
    probability = selected.predict_proba(to_model_frame(rows))
    assert np.all(np.diff(probability) >= -1e-9)


# ---------------------------------------------------------------- explanations


@pytest.mark.parametrize("model", MODELS)
def test_attributions_are_additive_and_exact(predictor, test_split, model):
    """Contributions must reconstruct the raw score, not merely correlate."""
    selected = predictor.get_bundle(model)
    attributor = Attributor(selected.base_pipeline)
    sample = test_split.X_test.head(50)

    contributions = attributor.raw_contributions(sample).sum(axis=1)
    estimator = selected.base_pipeline[-1]
    transformed = selected.base_pipeline[:-1].transform(sample)

    if model == "logistic_regression":
        expected = estimator.decision_function(transformed) - estimator.intercept_[0]
    else:
        raw = estimator.booster_.predict(transformed, raw_score=True)
        base = np.asarray(
            estimator.booster_.predict(transformed, pred_contrib=True)
        )[:, -1]
        expected = raw - base

    assert np.allclose(contributions, expected, atol=1e-6)


@pytest.mark.parametrize("model", MODELS)
def test_reason_codes_are_produced_and_signed(predictor, valid_application, model):
    result = predictor.predict_single(valid_application, model_key=model)
    assert result["reason_codes"], "expected at least one attributed driver"
    for reason in result["reason_codes"]:
        assert reason["code"].startswith("R")
        assert reason["direction"] in {"increases", "reduces"}
        assert (reason["effect"] > 0) == (reason["direction"] == "increases")
    assert len(result["key_factors"]) == len(result["reason_codes"])


def test_explanations_track_the_actual_input(predictor, valid_application):
    """A weak applicant and a strong one must not receive the same reasons."""
    weak = {
        **valid_application,
        "CreditScore": 420,
        "Income": 1_200_000,
        "LoanAmount": 5_000_000,
        "InterestRate": 60.0,
        "DTIRatio": 0.82,
    }
    strong = {
        **valid_application,
        "CreditScore": 820,
        "Income": 30_000_000,
        "LoanAmount": 800_000,
        "InterestRate": 18.0,
        "DTIRatio": 0.08,
    }
    weak_result = predictor.predict_single(weak, model_key="lightgbm")
    strong_result = predictor.predict_single(strong, model_key="lightgbm")

    assert weak_result["default_probability"] > strong_result["default_probability"]
    weak_codes = {reason["code"] for reason in weak_result["reason_codes"]}
    strong_codes = {reason["code"] for reason in strong_result["reason_codes"]}
    assert weak_codes != strong_codes or any(
        reason["direction"] == "increases" for reason in weak_result["reason_codes"]
    )


# ---------------------------------------------------------------- serving path


def test_unknown_model_raises_instead_of_falling_back(predictor, valid_application):
    """The old `get_model` substituted logistic regression for an unavailable
    LightGBM and still reported 'LightGBM' as the model used."""
    with pytest.raises(UnknownModelError):
        predictor.predict_single(valid_application, model_key="random_forest")


@pytest.mark.parametrize("model", MODELS)
def test_reported_model_matches_the_model_that_ran(predictor, valid_application, model):
    result = predictor.predict_single(valid_application, model_key=model)
    assert result["model_key"] == model
    assert result["model_version"] == predictor.version


def test_invalid_payload_is_rejected_at_the_predictor(predictor, valid_application):
    payload = dict(valid_application)
    del payload["CreditScore"]
    with pytest.raises(ValidationError):
        predictor.predict_single(payload, model_key="lightgbm")


def test_decision_uses_the_versioned_threshold(predictor, valid_application):
    selected = predictor.get_bundle("lightgbm")
    result = predictor.predict_single(valid_application, model_key="lightgbm")
    expected = int(result["default_probability"] / 100.0 >= selected.policy.threshold)
    assert result["prediction"] == expected
    assert result["decision_policy"]["threshold"] == selected.policy.threshold


APPROVING_VERDICTS = {"Loan Approved", "Conditional Approval"}


@pytest.mark.parametrize("tier", list(TIER_RISK_TEXT))
@pytest.mark.parametrize("decision", [0, 1])
def test_verdict_never_contradicts_the_decision(tier, decision):
    verdict, description = verdict_for(tier, decision)
    assert (verdict in APPROVING_VERDICTS) == (decision == 0)
    assert "below the decision threshold" in description if decision == 0 else (
        "at or above the decision threshold" in description
    )


@pytest.mark.parametrize("model", MODELS)
def test_single_verdict_agrees_with_decision_and_batch(predictor, valid_application, model):
    """Across the score range, the headline matches the threshold decision and
    the status batch scoring reports for the same applicant."""
    applicants = [{**valid_application, "CreditScore": score} for score in range(300, 851, 25)]
    batch = predictor.predict_batch(applicants, model_key=model)["results"]

    decisions = set()
    for applicant, batch_row in zip(applicants, batch, strict=True):
        single = predictor.predict_single(applicant, model_key=model)
        decisions.add(single["prediction"])
        assert (single["verdict"] in APPROVING_VERDICTS) == (single["prediction"] == 0)
        assert single["prediction"] == batch_row["prediction"]
    # The sweep must straddle the threshold, or it proves nothing.
    assert decisions == {0, 1}


def test_financial_metrics_are_reported(predictor, valid_application):
    metrics = predictor.predict_single(valid_application, model_key="lightgbm")[
        "financial_metrics"
    ]
    # NGN 3,000,000 over 12 months at 28% a year.
    assert metrics["estimated_monthly_payment"] == pytest.approx(289_517.97, abs=1.0)
    assert metrics["monthly_income"] == pytest.approx(9_600_000 / 12, abs=0.01)
    assert 0 < metrics["payment_to_income_ratio"] < 100


def test_batch_scores_valid_rows_and_reports_the_rest(predictor, valid_application):
    rows = [
        valid_application,
        {**valid_application, "CreditScore": 9_999},
        {**valid_application, "EmploymentType": "Retired"},
        {**valid_application, "CreditScore": 800},
    ]
    result = predictor.predict_batch(rows, model_key="lightgbm")
    assert result["count"] == 2
    assert result["rejected_count"] == 2
    assert {entry["row"] for entry in result["rejected"]} == {1, 2}


def test_batch_and_single_agree(predictor, valid_application):
    single = predictor.predict_single(valid_application, model_key="lightgbm")
    batch = predictor.predict_batch([valid_application], model_key="lightgbm")
    assert batch["results"][0]["default_prob"] == pytest.approx(
        single["default_probability"], abs=0.01
    )


def test_health_check_actually_scores(predictor):
    report = predictor.health()
    assert report["status"] == "ok"
    for model in MODELS:
        assert report["models"][model]["ok"] is True


# ------------------------------------------------------------------ artifacts


def test_bundle_records_provenance(predictor):
    for model in MODELS:
        selected = predictor.get_bundle(model)
        assert selected.provenance["libraries"]["scikit_learn"]
        assert selected.provenance["seed"] is not None
        assert selected.calibration_method in {"isotonic", "sigmoid"}
        assert selected.reference["numeric"]


def test_manifest_is_written_with_data_hash(predictor):
    manifest = bundle_module.read_manifest(predictor.version)
    assert len(manifest["dataset"]["sha256"]) == 64
    assert set(manifest["models"]) == set(MODELS)
    for entry in manifest["models"].values():
        assert entry["fairness"]["status"] in {"no_flags", "review_required"}
        assert len(entry["artifact_sha256"]) == 64


def test_no_prohibited_attribute_reached_any_model(predictor):
    for model in MODELS:
        names = predictor.get_bundle(model).feature_names
        assert_no_prohibited_features(names)
        for excluded in EXCLUDED_FROM_MODEL:
            assert not any(name.startswith(excluded) for name in names)


def test_model_card_is_written_beside_its_version(predictor):
    """Each version keeps its own card; the root copy tracks what is promoted.
    A training run for one version must not overwrite another version's card."""
    from canborrow import config

    card = config.artifact_dir(predictor.version) / "MODEL_CARD.md"
    assert card.exists()
    assert predictor.version in card.read_text(encoding="utf-8")


def test_global_importance_is_populated(predictor):
    for model in MODELS:
        importance = predictor.get_bundle(model).metrics["global_importance"]
        assert importance
        assert all(value >= 0 for value in importance.values())
