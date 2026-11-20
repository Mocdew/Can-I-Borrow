"""Validation is the boundary that stopped fabricated applicants being scored."""

from __future__ import annotations

import pytest

from canborrow.schema import (
    MONITORING_FIELDS,
    SCORED_FIELDS,
    ValidationError,
    validate_many,
    validate_record,
)


def test_valid_record_round_trips(valid_application):
    record = validate_record(valid_application)
    assert set(record.features) == set(SCORED_FIELDS)
    assert record.features["CreditScore"] == 690
    assert record.features["HasCoSigner"] == 0


@pytest.mark.parametrize("missing", ["CreditScore", "Income", "DTIRatio", "LoanTerm"])
def test_missing_field_is_rejected_not_defaulted(valid_application, missing):
    """The core regression. The old code substituted a literal for every
    absent field, so a mistyped CSV header produced hundreds of confident
    predictions about an applicant who did not exist."""
    payload = dict(valid_application)
    del payload[missing]
    with pytest.raises(ValidationError) as raised:
        validate_record(payload)
    assert any(missing in message for message in raised.value.errors)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("CreditScore", 9999),
        ("CreditScore", 12),
        ("Age", 4),
        ("DTIRatio", 1.4),
        ("LoanTerm", 900),
        ("InterestRate", -3),
        ("Income", 0),
    ],
)
def test_out_of_range_values_are_rejected(valid_application, field, value):
    payload = {**valid_application, field: value}
    with pytest.raises(ValidationError):
        validate_record(payload)


def test_unknown_category_is_rejected(valid_application):
    """Previously an unrecognised EmploymentType silently became the dropped
    reference level, i.e. it was scored as the first category."""
    payload = {**valid_application, "EmploymentType": "Retired"}
    with pytest.raises(ValidationError) as raised:
        validate_record(payload)
    assert "EmploymentType" in raised.value.errors[0]


def test_unparseable_binary_is_rejected(valid_application):
    payload = {**valid_application, "HasMortgage": "maybe"}
    with pytest.raises(ValidationError):
        validate_record(payload)


@pytest.mark.parametrize(
    ("value", "expected"), [("Yes", 1), ("yes", 1), ("TRUE", 1), ("No", 0), ("0", 0), (1, 1)]
)
def test_binary_tokens(valid_application, value, expected):
    record = validate_record({**valid_application, "HasCoSigner": value})
    assert record.features["HasCoSigner"] == expected


@pytest.mark.parametrize("text", ["₦9,600,000", "N9,600,000", "NGN 9,600,000", "9,600,000"])
def test_numeric_strings_with_naira_formatting(valid_application, text):
    record = validate_record({**valid_application, "Income": text})
    assert record.features["Income"] == 9_600_000.0


def test_all_errors_reported_at_once(valid_application):
    payload = {**valid_application, "CreditScore": 5_000, "Age": 2, "Education": "Wizardry"}
    with pytest.raises(ValidationError) as raised:
        validate_record(payload)
    assert len(raised.value.errors) == 3


def test_monitoring_fields_never_enter_the_feature_set(valid_application):
    """Protected attributes are accepted for fairness testing, kept separate."""
    record = validate_record(
        {**valid_application, "MaritalStatus": "Married", "HasDependents": "Yes"}
    )
    for field in MONITORING_FIELDS:
        assert field not in record.features
    assert record.monitoring["MaritalStatus"] == "Married"


def test_monitoring_fields_are_optional(valid_application):
    record = validate_record(valid_application)
    assert record.monitoring == {}


def test_batch_reports_bad_rows_by_index(valid_application):
    rows = [valid_application, {**valid_application, "CreditScore": 9_999}, valid_application]
    valid, failures = validate_many(rows)
    assert len(valid) == 2
    assert failures[0]["row"] == 1


def test_loan_id_is_captured(valid_application):
    record = validate_record({**valid_application, "LoanID": "ABC123"})
    assert record.record_id == "ABC123"
