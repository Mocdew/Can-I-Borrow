"""Feature engineering and encoding, as fitted transformers.

The old design hand-wrote the 22-column encoding in three places (the serving
path, the training script and an analysis notebook) and relied on
``pd.get_dummies(drop_first=True)`` producing categories in the same order as a
checked-in JSON file. That contract could only be verified by reading all three
copies. Here the preprocessor is a single fitted object serialized inside the
model, so training and serving cannot disagree by construction.

Two substantive changes beyond the refactor:

* Ratio features that actually drive consumer credit risk are computed and fed
  to the model. The amortized instalment and payment-to-income were previously
  calculated for display only and never shown to the estimator.
* Categoricals are fully one-hot encoded with no dropped reference level. With
  ``drop_first`` an unrecognised category silently became the reference level -
  an unknown ``EmploymentType`` was scored as the first category. Now an unrecognised
  category maps to an all-zero group that is distinguishable from every known
  value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import policy
from .schema import (
    EDUCATION_LEVELS,
    EMPLOYMENT_TYPES,
    FALSE_TOKENS,
    LOAN_PURPOSES,
    TRUE_TOKENS,
)

RAW_NUMERIC: tuple[str, ...] = (
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
)

ENGINEERED_NUMERIC: tuple[str, ...] = (
    "MonthlyPayment",
    "PaymentToIncome",
    "LoanToIncome",
    "TotalInterestBurden",
    "EmploymentYears",
    "LoanPerCreditLine",
    "IncomePerCreditLine",
    "ResidualMonthlyIncome",
    "CreditScoreBand",
)

ORDINAL_FEATURES: tuple[str, ...] = ("Education",)
BINARY_FEATURES: tuple[str, ...] = ("HasMortgage", "HasCoSigner")
NOMINAL_FEATURES: tuple[str, ...] = ("EmploymentType", "LoanPurpose")

#: Score band edges (sub-prime through super-prime), encoded as an ordinal.
CREDIT_SCORE_BAND_EDGES: tuple[int, ...] = (580, 670, 740, 800)

#: Direction each feature is required to move default risk. Underwriting models
#: are expected to be monotone in these quantities, and the "what-if" simulator
#: is only coherent if dragging a slider moves risk the right way. Enforced for
#: gradient boosting via `monotone_constraints`; naturally satisfied by a linear
#: model with the expected coefficient signs.
MONOTONE_DIRECTIONS: dict[str, int] = {
    "CreditScore": -1,
    "CreditScoreBand": -1,
    "Income": -1,
    "MonthsEmployed": -1,
    "EmploymentYears": -1,
    "IncomePerCreditLine": -1,
    "ResidualMonthlyIncome": -1,
    "InterestRate": 1,
    "LoanAmount": 1,
    "DTIRatio": 1,
    "MonthlyPayment": 1,
    "PaymentToIncome": 1,
    "LoanToIncome": 1,
    "TotalInterestBurden": 1,
    "LoanPerCreditLine": 1,
}

MODEL_INPUT_COLUMNS: tuple[str, ...] = (
    RAW_NUMERIC + ORDINAL_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES
)

#: Canonical column order emitted by the feature engineer. Declared once and
#: used by both `transform` and `get_feature_names_out` so the two cannot drift.
ENGINEERED_OUTPUT_COLUMNS: tuple[str, ...] = (
    RAW_NUMERIC + ENGINEERED_NUMERIC + ORDINAL_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES
)


def normalise_binary(series: pd.Series, column: str) -> pd.Series:
    """Coerce a Yes/No column to 0/1 regardless of how it arrived.

    Training reads raw CSV strings ("Yes"/"No"); serving passes values already
    validated to 0/1. Normalising inside the transformer is what keeps the two
    paths byte-identical - the previous design maintained two separate encoders
    and could only be checked by reading both.
    """
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        values = series.astype(float)
        if not values.isin([0.0, 1.0]).all():
            raise ValueError(f"{column} must be 0/1 or Yes/No")
        return values

    def _token(value: str) -> float | None:
        if value in TRUE_TOKENS:
            return 1.0
        return 0.0 if value in FALSE_TOKENS else None

    tokens = series.astype(str).str.strip().str.lower()
    mapped = tokens.map(_token)
    if mapped.isna().any():
        bad = sorted(set(tokens[mapped.isna()]))[:5]
        raise ValueError(f"{column} contains unrecognised values: {bad}")
    return mapped.astype(float)


def monthly_instalment(
    principal: np.ndarray, annual_rate_pct: np.ndarray, term_months: np.ndarray
) -> np.ndarray:
    """Standard amortized payment, vectorized, with a safe zero-rate branch."""
    principal = np.asarray(principal, dtype=float)
    term = np.maximum(np.asarray(term_months, dtype=float), 1.0)
    monthly_rate = np.asarray(annual_rate_pct, dtype=float) / 100.0 / 12.0

    positive = monthly_rate > 1e-12
    growth = np.power(1.0 + np.where(positive, monthly_rate, 0.0), term)
    denominator = np.where(positive, growth - 1.0, 1.0)
    amortized = principal * monthly_rate * growth / np.where(denominator == 0, 1.0, denominator)
    return np.where(positive, amortized, principal / term)


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive affordability ratios from the raw application fields.

    Stateless with respect to the data, but implemented as a transformer so it
    is serialized with the model and applied identically at training and
    inference time.
    """

    def fit(self, X: pd.DataFrame, y=None) -> FinancialFeatureEngineer:  # noqa: N803
        missing = [column for column in MODEL_INPUT_COLUMNS if column not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")
        self.n_features_in_ = len(MODEL_INPUT_COLUMNS)
        self.feature_names_in_ = np.asarray(MODEL_INPUT_COLUMNS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        missing = [column for column in MODEL_INPUT_COLUMNS if column not in X.columns]
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        frame = X.loc[:, list(MODEL_INPUT_COLUMNS)].copy()
        for column in RAW_NUMERIC:
            frame[column] = pd.to_numeric(frame[column], errors="raise").astype(float)
        for column in BINARY_FEATURES:
            frame[column] = normalise_binary(frame[column], column)

        income = frame["Income"].to_numpy()
        loan_amount = frame["LoanAmount"].to_numpy()
        term = frame["LoanTerm"].to_numpy()
        rate = frame["InterestRate"].to_numpy()
        credit_lines = np.maximum(frame["NumCreditLines"].to_numpy(), 1.0)

        # Income is validated to be >= 1000, so no zero-division guard is needed;
        # the maximum() calls below defend against unvalidated training data.
        monthly_income = np.maximum(income, 1.0) / 12.0
        payment = monthly_instalment(loan_amount, rate, term)

        frame["MonthlyPayment"] = payment
        frame["PaymentToIncome"] = payment / monthly_income
        frame["LoanToIncome"] = loan_amount / np.maximum(income, 1.0)
        frame["TotalInterestBurden"] = (rate / 100.0) * (term / 12.0)
        frame["EmploymentYears"] = frame["MonthsEmployed"].to_numpy() / 12.0
        frame["LoanPerCreditLine"] = loan_amount / credit_lines
        frame["IncomePerCreditLine"] = income / credit_lines
        # What is left each month after the new instalment and existing debt
        # service - the quantity an underwriter actually cares about.
        frame["ResidualMonthlyIncome"] = (
            monthly_income * (1.0 - frame["DTIRatio"].to_numpy()) - payment
        )
        frame["CreditScoreBand"] = np.digitize(
            frame["CreditScore"].to_numpy(), CREDIT_SCORE_BAND_EDGES
        ).astype(float)

        return frame.loc[:, list(ENGINEERED_OUTPUT_COLUMNS)]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(ENGINEERED_OUTPUT_COLUMNS, dtype=object)


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Feature engineering followed by encoding.

    Args:
        scale: standardize numeric columns. Required for a regularized linear
            model so coefficients are comparable; unnecessary for trees.
    """
    numeric_columns = list(RAW_NUMERIC + ENGINEERED_NUMERIC)

    numeric_step = StandardScaler() if scale else "passthrough"

    encoder = ColumnTransformer(
        transformers=[
            ("num", numeric_step, numeric_columns),
            (
                "ord",
                OrdinalEncoder(
                    categories=[list(EDUCATION_LEVELS)],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                list(ORDINAL_FEATURES),
            ),
            ("bin", "passthrough", list(BINARY_FEATURES)),
            (
                "nom",
                # No dropped reference level: an unknown category becomes an
                # all-zero group rather than impersonating the baseline.
                OneHotEncoder(
                    categories=[list(EMPLOYMENT_TYPES), list(LOAN_PURPOSES)],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                list(NOMINAL_FEATURES),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline([("engineer", FinancialFeatureEngineer()), ("encode", encoder)])


def monotone_constraint_vector(feature_names: list[str] | np.ndarray) -> list[int]:
    """Map `MONOTONE_DIRECTIONS` onto the encoder's output column order.

    One-hot columns receive no constraint: the direction of, say, "Unemployed"
    is an empirical question, not a policy one.
    """
    return [MONOTONE_DIRECTIONS.get(str(name), 0) for name in feature_names]


def to_model_frame(records: list[dict]) -> pd.DataFrame:
    """Build the estimator input frame from validated records.

    Columns are selected explicitly, which is what keeps monitoring-only
    attributes out of the model matrix.
    """
    frame = pd.DataFrame.from_records(records)
    missing = [column for column in MODEL_INPUT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    return frame.loc[:, list(MODEL_INPUT_COLUMNS)]


policy.assert_no_prohibited_features(MODEL_INPUT_COLUMNS)
