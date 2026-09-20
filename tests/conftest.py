"""Shared fixtures.

Tests train a real (small) model on synthetic data rather than asserting
against checked-in artifacts. The previous suite hardcoded prediction labels
for the shipped `.pkl` files, so it broke on any retrain while testing none of
the code that could actually go wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from canborrow import config
from canborrow.schema import EDUCATION_LEVELS, EMPLOYMENT_TYPES, LOAN_PURPOSES, MARITAL_STATUSES

N_ROWS = 4_000


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """A dataset with the real schema and a genuine signal.

    The target depends on affordability in the direction the monotone
    constraints assert, so a correctly wired pipeline should learn it.
    """
    rng = np.random.default_rng(20240917)

    income = rng.lognormal(mean=11.0, sigma=0.45, size=N_ROWS).clip(12_000, 400_000)
    credit_score = rng.normal(680, 80, N_ROWS).clip(300, 850)
    loan_amount = (income * rng.uniform(0.1, 1.4, N_ROWS)).clip(1_000, 400_000)
    interest_rate = (22.0 - (credit_score - 300) / 550 * 15.0 + rng.normal(0, 2.0, N_ROWS)).clip(
        2.0, 45.0
    )
    dti = rng.beta(2.5, 5.0, N_ROWS).clip(0.01, 0.95)
    months_employed = rng.integers(0, 400, N_ROWS)

    frame = pd.DataFrame(
        {
            "LoanID": [f"T{index:06d}" for index in range(N_ROWS)],
            "Age": rng.integers(18, 90, N_ROWS),
            "Income": income.round(2),
            "LoanAmount": loan_amount.round(2),
            "CreditScore": credit_score.round().astype(int),
            "MonthsEmployed": months_employed,
            "NumCreditLines": rng.integers(0, 12, N_ROWS),
            "InterestRate": interest_rate.round(2),
            "LoanTerm": rng.choice([12, 24, 36, 48, 60], N_ROWS),
            "DTIRatio": dti.round(3),
            "Education": rng.choice(EDUCATION_LEVELS, N_ROWS),
            "EmploymentType": rng.choice(EMPLOYMENT_TYPES, N_ROWS),
            "MaritalStatus": rng.choice(MARITAL_STATUSES, N_ROWS),
            "HasMortgage": rng.choice(["Yes", "No"], N_ROWS),
            "HasDependents": rng.choice(["Yes", "No"], N_ROWS),
            "LoanPurpose": rng.choice(LOAN_PURPOSES, N_ROWS),
            "HasCoSigner": rng.choice(["Yes", "No"], N_ROWS),
        }
    )

    # Latent risk: worse credit, higher leverage, higher rate, shorter tenure.
    logit = (
        -2.6
        - 2.4 * (frame["CreditScore"] - 680) / 80
        + 1.8 * (frame["LoanAmount"] / frame["Income"])
        + 2.0 * frame["DTIRatio"]
        + 0.08 * frame["InterestRate"]
        - 0.004 * frame["MonthsEmployed"]
        - 0.6 * (frame["HasCoSigner"] == "Yes")
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    frame["Default"] = (rng.uniform(size=N_ROWS) < probability).astype(int)
    return frame


@pytest.fixture(scope="session")
def synthetic_csv(synthetic_frame: pd.DataFrame, tmp_path_factory) -> object:
    path = tmp_path_factory.mktemp("data") / "synthetic_loans.csv"
    synthetic_frame.to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_version(synthetic_csv, tmp_path_factory, monkeypatch_session) -> str:
    """Train both models on synthetic data into an isolated artifact root."""
    from canborrow.training import train

    artifact_root = tmp_path_factory.mktemp("artifacts")
    monkeypatch_session.setattr(config, "ARTIFACT_ROOT", artifact_root)
    monkeypatch_session.setattr(config, "SCORE_LOG_PATH", artifact_root / "scores.jsonl")
    monkeypatch_session.setattr(config, "DATA_PATH", synthetic_csv)
    # Keep a test run from overwriting the model card for the promoted model.
    monkeypatch_session.setattr(config, "MODEL_CARD_PATH", artifact_root / "MODEL_CARD.md")

    exit_code = train.main(["--data", str(synthetic_csv), "--promote"])
    assert exit_code == 0
    from canborrow import bundle

    return bundle.resolve_version("latest")


@pytest.fixture(scope="session")
def monkeypatch_session():
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    yield patcher
    patcher.undo()


@pytest.fixture(scope="session")
def predictor(trained_version):
    from canborrow.predictor import LoanDefaultPredictor

    return LoanDefaultPredictor(version=trained_version)


@pytest.fixture
def valid_application() -> dict:
    return {
        "Age": 42,
        "Income": 85_000,
        "LoanAmount": 35_000,
        "CreditScore": 710,
        "MonthsEmployed": 64,
        "NumCreditLines": 3,
        "InterestRate": 8.5,
        "LoanTerm": 36,
        "DTIRatio": 0.28,
        "Education": "Bachelor's",
        "EmploymentType": "Full-time",
        "LoanPurpose": "Home",
        "HasMortgage": "No",
        "HasCoSigner": "No",
    }


@pytest.fixture
def client(trained_version, monkeypatch):
    from canborrow.api.app import create_app

    settings = config.ServingConfig(
        model_version=trained_version,
        default_model="lightgbm",
        cors_origins=(),
        rate_limit_per_minute=0,  # disabled for tests
        enable_score_log=False,
        expose_errors=False,
    )
    app = create_app(settings)
    app.config.update(TESTING=True)
    return app.test_client()
