"""Feature engineering and encoding contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from canborrow.features import (
    ENGINEERED_NUMERIC,
    MODEL_INPUT_COLUMNS,
    MONOTONE_DIRECTIONS,
    FinancialFeatureEngineer,
    build_preprocessor,
    monotone_constraint_vector,
    monthly_instalment,
    to_model_frame,
)
from canborrow.policy import EXCLUDED_FROM_MODEL, PolicyViolation, assert_no_prohibited_features
from canborrow.schema import validate_record


@pytest.fixture
def frame(valid_application):
    return to_model_frame([validate_record(valid_application).features])


def test_amortisation_matches_closed_form():
    """35,000 over 36 months at 8.5% APR."""
    payment = monthly_instalment(np.array([35_000.0]), np.array([8.5]), np.array([36.0]))[0]
    rate = 0.085 / 12
    expected = 35_000 * rate * (1 + rate) ** 36 / ((1 + rate) ** 36 - 1)
    assert payment == pytest.approx(expected, rel=1e-12)
    assert payment == pytest.approx(1104.85, abs=0.5)


def test_zero_rate_falls_back_to_straight_line():
    payment = monthly_instalment(np.array([12_000.0]), np.array([0.0]), np.array([24.0]))[0]
    assert payment == pytest.approx(500.0)


def test_engineered_columns_are_present_and_finite(frame):
    engineered = FinancialFeatureEngineer().fit(frame).transform(frame)
    for column in ENGINEERED_NUMERIC:
        assert column in engineered.columns
        assert np.isfinite(engineered[column]).all()


def test_payment_to_income_is_a_fraction(frame):
    engineered = FinancialFeatureEngineer().fit(frame).transform(frame)
    payment = engineered["MonthlyPayment"].iloc[0]
    monthly_income = frame["Income"].iloc[0] / 12
    assert engineered["PaymentToIncome"].iloc[0] == pytest.approx(payment / monthly_income)


def test_unknown_category_encodes_to_all_zeros(frame):
    """With `drop_first` an unknown category impersonated the reference level.
    Full one-hot makes it distinguishable."""
    preprocessor = build_preprocessor(scale=False).fit(frame)
    names = [str(name) for name in preprocessor.get_feature_names_out()]

    unknown = frame.copy()
    unknown.loc[:, "EmploymentType"] = "Retired"
    encoded = preprocessor.transform(unknown)

    columns = [index for index, name in enumerate(names) if name.startswith("EmploymentType_")]
    assert columns, "expected one-hot columns for EmploymentType"
    assert np.allclose(encoded[0, columns], 0.0)

    known = preprocessor.transform(frame)
    assert known[0, columns].sum() == pytest.approx(1.0)


def test_encoder_output_order_is_stable(frame):
    first = build_preprocessor(scale=True).fit(frame).get_feature_names_out()
    second = build_preprocessor(scale=True).fit(frame).get_feature_names_out()
    assert list(first) == list(second)


def test_monotone_vector_aligns_with_encoder_output(frame):
    preprocessor = build_preprocessor(scale=False).fit(frame)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    constraints = monotone_constraint_vector(names)

    assert len(constraints) == len(names)
    assert constraints[names.index("CreditScore")] == -1
    assert constraints[names.index("InterestRate")] == 1
    assert constraints[names.index("PaymentToIncome")] == 1
    # One-hot columns are left unconstrained.
    for index, name in enumerate(names):
        if name.startswith(("EmploymentType_", "LoanPurpose_")):
            assert constraints[index] == 0


def test_every_constrained_feature_exists(frame):
    preprocessor = build_preprocessor(scale=False).fit(frame)
    names = {str(name) for name in preprocessor.get_feature_names_out()}
    assert set(MONOTONE_DIRECTIONS) <= names


def test_prohibited_attributes_are_absent_from_the_model_matrix(frame):
    preprocessor = build_preprocessor(scale=True).fit(frame)
    names = [str(name) for name in preprocessor.get_feature_names_out()]
    assert_no_prohibited_features(names)
    for excluded in EXCLUDED_FROM_MODEL:
        assert not any(name.startswith(excluded) for name in names)


def test_policy_guard_actually_fires():
    with pytest.raises(PolicyViolation):
        assert_no_prohibited_features(["Income", "MaritalStatus_Married"])


def test_model_frame_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required input columns"):
        to_model_frame([{"Age": 30}])


def test_model_frame_drops_extra_columns(valid_application):
    record = validate_record({**valid_application, "MaritalStatus": "Single"})
    built = to_model_frame([{**record.features, **record.monitoring}])
    assert list(built.columns) == list(MODEL_INPUT_COLUMNS)
    assert "MaritalStatus" not in built.columns


def test_transform_is_row_order_independent(frame):
    doubled = pd.concat([frame, frame], ignore_index=True)
    preprocessor = build_preprocessor(scale=True).fit(doubled)
    encoded = preprocessor.transform(doubled)
    assert np.allclose(encoded[0], encoded[1])
