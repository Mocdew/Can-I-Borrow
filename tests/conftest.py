"""Shared fixtures.

Tests train a real (small) model on synthetic data rather than asserting
against checked-in artifacts. The previous suite hardcoded prediction labels
for the shipped `.pkl` files, so it broke on any retrain while testing none of
the code that could actually go wrong.
"""

from __future__ import annotations

import pandas as pd
import pytest

from canborrow import config, synthetic_ng

N_ROWS = 4_000


@pytest.fixture(scope="session")
def synthetic_frame() -> pd.DataFrame:
    """A small synthetic Nigerian loan book with the real schema and a genuine signal.

    Uses the same generator as the default training data, whose latent risk
    moves in the directions the monotone constraints assert, so a correctly
    wired pipeline should learn it.
    """
    return synthetic_ng.generate(rows=N_ROWS, seed=20240917)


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
        "Age": 38,
        "Income": 9_600_000,
        "LoanAmount": 3_000_000,
        "CreditScore": 690,
        "MonthsEmployed": 64,
        "NumCreditLines": 2,
        "InterestRate": 28.0,
        "LoanTerm": 12,
        "DTIRatio": 0.28,
        "Education": "HND/Bachelor's",
        "EmploymentType": "Salaried (Private)",
        "LoanPurpose": "Rent",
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
