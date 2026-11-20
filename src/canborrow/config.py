"""Central configuration.

Every path and tunable that used to be a literal scattered through the code
lives here so that training, serving and tests cannot drift apart.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Training data. Defaults to the synthetic Nigerian loan book produced by
#: `python -m canborrow.synthetic_ng`; point CANBORROW_DATA at a real Nigerian
#: loan book (same columns, amounts in Naira) to replace it.
DATA_PATH = Path(
    os.environ.get("CANBORROW_DATA", PROJECT_ROOT / "data" / "nigeria_loans_synthetic.csv")
)
ARTIFACT_ROOT = Path(os.environ.get("CANBORROW_ARTIFACTS", PROJECT_ROOT / "artifacts"))
SCORE_LOG_PATH = Path(
    os.environ.get("CANBORROW_SCORE_LOG", PROJECT_ROOT / "artifacts" / "scores.jsonl")
)
#: Model card for the currently promoted version. Every version also keeps its
#: own card beside its manifest; this copy tracks whatever is being served.
MODEL_CARD_PATH = Path(os.environ.get("CANBORROW_MODEL_CARD", PROJECT_ROOT / "MODEL_CARD.md"))

TARGET_COLUMN = "Default"
ID_COLUMN = "LoanID"

#: Three-way split. The calibration slice is held out from model fitting so the
#: calibrator is never fitted on data the classifier has already seen.
TEST_FRACTION = 0.20
CALIBRATION_FRACTION = 0.20
RANDOM_SEED = 42

#: Relative cost of missing a default versus rejecting a good applicant.
#: Placeholders - replace with validated net-loss estimates (EAD, LGD,
#: foregone margin, review cost) before any production use.
FALSE_POSITIVE_COST = 1.0
FALSE_NEGATIVE_COST = 10.0

#: Risk tiers are expressed as multiples of the observed base rate rather than
#: absolute cutoffs, so they stay meaningful when prevalence shifts.
TIER_PREVALENCE_MULTIPLES = (0.5, 1.0, 2.0)
TIER_NAMES = ("Low Risk", "Moderate Risk", "Elevated Risk", "Critical Risk")
TIER_COLORS = ("success", "warning", "caution", "danger")

#: Maximum rows accepted by the batch endpoint. Exceeding it is an error,
#: never a silent truncation.
MAX_BATCH_ROWS = int(os.environ.get("CANBORROW_MAX_BATCH_ROWS", "5000"))
MAX_UPLOAD_BYTES = int(os.environ.get("CANBORROW_MAX_UPLOAD_BYTES", str(16 * 1024 * 1024)))

#: Population Stability Index thresholds (industry convention).
PSI_WARN = 0.10
PSI_ALERT = 0.25


@dataclass(frozen=True)
class ServingConfig:
    """Runtime configuration for the Flask application."""

    model_version: str = os.environ.get("CANBORROW_MODEL_VERSION", "latest")
    default_model: str = os.environ.get("CANBORROW_DEFAULT_MODEL", "lightgbm")
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.environ.get("CANBORROW_CORS_ORIGINS", "").split(",")
            if origin.strip()
        )
    )
    rate_limit_per_minute: int = int(os.environ.get("CANBORROW_RATE_LIMIT", "120"))
    enable_score_log: bool = os.environ.get("CANBORROW_SCORE_LOG_ENABLED", "1") == "1"
    expose_errors: bool = os.environ.get("CANBORROW_EXPOSE_ERRORS", "0") == "1"


def artifact_dir(version: str) -> Path:
    return ARTIFACT_ROOT / version


def latest_pointer() -> Path:
    return ARTIFACT_ROOT / "latest.json"
