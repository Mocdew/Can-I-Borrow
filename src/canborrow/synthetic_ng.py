"""Synthetic Nigerian consumer-loan dataset.

No public, loan-level Nigerian dataset with repayment outcomes is available to
this project, so this module generates a realistic *demonstration* dataset in
the same schema the pipeline trains on. Everything is in Naira and reflects the
Nigerian lending environment:

* Incomes follow the shape of Nigerian earnings by employment category (civil
  servants on IPPIS payroll, private-sector salary earners, traders and
  artisans, self-employed business owners), floored near the national minimum
  wage (NGN 70,000 a month from 2024).
* Interest rates sit on top of a high policy rate (CBN MPR in the high 20s
  through 2024-25): commercial-bank consumer loans in the 25-35% range,
  microfinance and digital lenders far higher for small, short loans.
* Loan purposes and terms match local demand: school fees, rent (often paid a
  year upfront), trade and business stock, medical bills, agriculture, cars and
  housing. Most consumer loans are short; housing loans are long.
* Bureau scores use the 300-850 range used by Nigerian credit bureaus, with
  many thin-file applicants clustered low because credit penetration is low.
* Guarantors are common; mortgages are rare.

The default outcome is drawn from a stated latent-risk model (see
``_default_logit``). A model trained on this data learns those stated
relationships, not observed Nigerian repayment behaviour. Treat any results as
a demonstration until the model is retrained on a lender's real loan book.

Marital status and dependents are generated for fair-lending monitoring only
and deliberately have no effect on the outcome.

Usage::

    python -m canborrow.synthetic_ng --rows 120000 --out data/nigeria_loans_synthetic.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .features import monthly_instalment
from .schema import EDUCATION_LEVELS, EMPLOYMENT_TYPES, LOAN_PURPOSES, MARITAL_STATUSES

DEFAULT_ROWS = 120_000
DEFAULT_SEED = 2348
#: Target share of loans that default. Bank NPL ratios are lower, but this
#: portfolio includes microfinance and digital consumer lending, where
#: default rates are materially higher.
TARGET_DEFAULT_RATE = 0.13

MINIMUM_WAGE_MONTHLY = 70_000

#: Share of applicants in each employment category.
EMPLOYMENT_MIX = {
    "Salaried (Private)": 0.30,
    "Civil Servant": 0.20,
    "Self-employed": 0.17,
    "Trader/Artisan": 0.25,
    "Unemployed": 0.08,
}

#: Median monthly income (NGN) and log-spread by employment category.
INCOME_PROFILE = {
    "Salaried (Private)": (380_000, 0.75),
    "Civil Servant": (230_000, 0.50),
    "Self-employed": (420_000, 0.95),
    "Trader/Artisan": (210_000, 0.70),
    "Unemployed": (75_000, 0.55),
}

#: Education mix (aligned with EDUCATION_LEVELS) by employment category.
EDUCATION_MIX = {
    "Salaried (Private)": (0.02, 0.15, 0.18, 0.50, 0.15),
    "Civil Servant": (0.02, 0.18, 0.25, 0.43, 0.12),
    "Self-employed": (0.05, 0.30, 0.20, 0.35, 0.10),
    "Trader/Artisan": (0.18, 0.50, 0.17, 0.13, 0.02),
    "Unemployed": (0.12, 0.40, 0.18, 0.27, 0.03),
}

#: Purpose mix (aligned with LOAN_PURPOSES) by employment category.
PURPOSE_MIX = {
    #                    Bus   Fees  Rent  Auto  Home  Med   Agric Other
    "Salaried (Private)": (0.08, 0.22, 0.24, 0.13, 0.08, 0.08, 0.02, 0.15),
    "Civil Servant": (0.07, 0.25, 0.22, 0.10, 0.10, 0.08, 0.05, 0.13),
    "Self-employed": (0.42, 0.12, 0.12, 0.08, 0.06, 0.05, 0.07, 0.08),
    "Trader/Artisan": (0.50, 0.14, 0.11, 0.03, 0.02, 0.06, 0.06, 0.08),
    "Unemployed": (0.18, 0.20, 0.18, 0.01, 0.00, 0.20, 0.08, 0.15),
}

#: Loan size as a multiple of *monthly* income: (low, high) per purpose.
AMOUNT_MULTIPLE = {
    "Business": (1.0, 8.0),
    "School Fees": (0.8, 4.0),
    "Rent": (1.5, 6.0),
    "Auto": (6.0, 24.0),
    "Home": (20.0, 90.0),
    "Medical": (0.4, 3.0),
    "Agriculture": (1.0, 6.0),
    "Other": (0.3, 3.0),
}

#: Term options in months, and their probabilities, per purpose.
TERM_OPTIONS = {
    "Business": ((3, 6, 12, 18, 24), (0.15, 0.30, 0.35, 0.10, 0.10)),
    "School Fees": ((3, 6, 9, 12), (0.25, 0.40, 0.15, 0.20)),
    "Rent": ((6, 9, 12, 18), (0.20, 0.15, 0.55, 0.10)),
    "Auto": ((12, 24, 36, 48), (0.20, 0.35, 0.30, 0.15)),
    "Home": ((60, 120, 180, 240), (0.25, 0.35, 0.25, 0.15)),
    "Medical": ((1, 3, 6, 12), (0.20, 0.40, 0.30, 0.10)),
    "Agriculture": ((6, 9, 12, 18), (0.30, 0.25, 0.35, 0.10)),
    "Other": ((1, 3, 6, 12), (0.25, 0.35, 0.25, 0.15)),
}

#: Additive risk effects (log-odds) for categorical attributes.
EMPLOYMENT_RISK = {
    "Salaried (Private)": 0.00,
    # Payroll (IPPIS) deduction of repayments lowers civil-servant risk.
    "Civil Servant": -0.45,
    "Self-employed": 0.20,
    "Trader/Artisan": 0.25,
    "Unemployed": 0.95,
}
PURPOSE_RISK = {
    "Business": 0.15,
    "School Fees": 0.05,
    "Rent": 0.00,
    "Auto": -0.20,
    "Home": -0.35,
    "Medical": 0.30,
    "Agriculture": 0.35,
    "Other": 0.20,
}


# The generator must cover exactly the categories the schema accepts.
assert set(EMPLOYMENT_MIX) == set(EMPLOYMENT_TYPES) == set(INCOME_PROFILE)
assert set(PURPOSE_RISK) == set(LOAN_PURPOSES) == set(AMOUNT_MULTIPLE) == set(TERM_OPTIONS)


def _choice_by_group(rng, groups: np.ndarray, mix: dict, options) -> np.ndarray:
    out = np.empty(len(groups), dtype=object)
    for group, weights in mix.items():
        mask = groups == group
        weights = np.asarray(weights, dtype=float)
        out[mask] = rng.choice(options, size=mask.sum(), p=weights / weights.sum())
    return out


def _default_logit(frame: pd.DataFrame) -> np.ndarray:
    """Latent default risk, before the intercept.

    Directions match ``features.MONOTONE_DIRECTIONS``: risk falls with credit
    score, income, tenure and residual income, and rises with the interest
    rate, loan size, debt-to-income and repayment burden. Marital status and
    dependents are intentionally absent.
    """
    income = frame["Income"].to_numpy()
    monthly_income = income / 12.0
    payment = monthly_instalment(
        frame["LoanAmount"].to_numpy(),
        frame["InterestRate"].to_numpy(),
        frame["LoanTerm"].to_numpy(),
    )
    payment_to_income = payment / monthly_income
    dti = frame["DTIRatio"].to_numpy()
    residual_share = (monthly_income * (1.0 - dti) - payment) / monthly_income

    return (
        -2.1 * (frame["CreditScore"].to_numpy() - 600) / 100
        + 2.2 * np.clip(payment_to_income, 0, 2.5)
        + 1.6 * dti
        - 0.9 * np.clip(residual_share, -1.0, 1.0)
        + 0.022 * frame["InterestRate"].to_numpy()
        - 0.35 * np.log1p(monthly_income / MINIMUM_WAGE_MONTHLY)
        - 0.30 * np.log1p(frame["MonthsEmployed"].to_numpy() / 12.0)
        + 0.06 * np.maximum(frame["NumCreditLines"].to_numpy() - 3, 0)
        - 0.55 * (frame["HasCoSigner"] == "Yes").to_numpy()
        - 0.20 * (frame["HasMortgage"] == "Yes").to_numpy()
        + frame["EmploymentType"].map(EMPLOYMENT_RISK).to_numpy()
        + frame["LoanPurpose"].map(PURPOSE_RISK).to_numpy()
        - 0.06 * frame["Education"].map({e: i for i, e in enumerate(EDUCATION_LEVELS)}).to_numpy()
    )


def _calibrate_intercept(logit: np.ndarray, target: float) -> float:
    """Find the intercept that gives the target mean default probability."""
    low, high = -15.0, 15.0
    for _ in range(80):
        mid = (low + high) / 2
        rate = np.mean(1.0 / (1.0 + np.exp(-(logit + mid))))
        if rate > target:
            high = mid
        else:
            low = mid
    return (low + high) / 2


def generate(
    rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    default_rate: float = TARGET_DEFAULT_RATE,
) -> pd.DataFrame:
    """Generate a synthetic Nigerian loan book in the training schema."""
    rng = np.random.default_rng(seed)

    employment = rng.choice(
        list(EMPLOYMENT_MIX), size=rows, p=np.array(list(EMPLOYMENT_MIX.values()))
    )

    # Working-age skew: most borrowers are 22-55.
    age = np.clip(np.round(rng.gamma(shape=9.0, scale=4.1, size=rows)), 18, 75).astype(int)
    age = np.where(employment == "Civil Servant", np.clip(age, 21, 60), age)

    education = _choice_by_group(rng, employment, EDUCATION_MIX, list(EDUCATION_LEVELS))
    education_rank = pd.Series(education).map(
        {e: i for i, e in enumerate(EDUCATION_LEVELS)}
    ).to_numpy()

    median = np.array([INCOME_PROFILE[e][0] for e in employment], dtype=float)
    spread = np.array([INCOME_PROFILE[e][1] for e in employment], dtype=float)
    # Higher qualification and experience lift earnings.
    experience_lift = np.clip((age - 22) / 25, 0, 1.2) * 0.35
    education_lift = (education_rank - 2) * 0.18
    monthly_income = median * np.exp(
        rng.normal(0, spread) + experience_lift + education_lift
    )
    monthly_income = np.clip(monthly_income, 30_000, 60_000_000)
    floor = np.where(employment == "Unemployed", 30_000, MINIMUM_WAGE_MONTHLY)
    monthly_income = np.maximum(monthly_income, floor)
    income = np.round(monthly_income * 12, -3)

    max_tenure = np.maximum((age - 18) * 12, 0)
    months_employed = np.where(
        employment == "Unemployed",
        rng.integers(0, 6, rows),
        np.minimum(np.round(rng.exponential(60, rows)), max_tenure),
    ).astype(int)

    # Thin files are common: score centred low, lifted by income and tenure.
    credit_score = (
        560
        + 25 * np.log1p(monthly_income / MINIMUM_WAGE_MONTHLY)
        + 0.15 * np.minimum(months_employed, 240)
        + rng.normal(0, 75, rows)
    )
    credit_score = np.clip(np.round(credit_score), 300, 850).astype(int)

    num_credit_lines = np.minimum(rng.poisson(1.4, rows) + (credit_score > 650), 12)

    purpose = _choice_by_group(rng, employment, PURPOSE_MIX, list(LOAN_PURPOSES))
    # Long-dated housing loans need a formal, reasonably paid borrower.
    small_earner = (monthly_income < 250_000) | (employment == "Unemployed")
    purpose = np.where((purpose == "Home") & small_earner, "Rent", purpose)

    low = np.array([AMOUNT_MULTIPLE[p][0] for p in purpose])
    high = np.array([AMOUNT_MULTIPLE[p][1] for p in purpose])
    loan_amount = monthly_income * rng.uniform(low, high)
    loan_amount = np.clip(np.round(loan_amount, -3), 10_000, 2_000_000_000)

    term = np.empty(rows, dtype=int)
    for name, (options, weights) in TERM_OPTIONS.items():
        mask = purpose == name
        term[mask] = rng.choice(options, size=mask.sum(), p=weights)

    # Pricing: bank loans ~25-35%; small, short loans from microfinance and
    # digital lenders carry far higher annualised rates.
    digital_or_mfb = (loan_amount < 500_000) & (term <= 6)
    rate = (
        24.0
        + (700 - credit_score) / 550 * 14.0
        + np.where(digital_or_mfb, rng.uniform(15, 70, rows), 0.0)
        + np.where(purpose == "Home", -6.0, 0.0)
        + rng.normal(0, 2.5, rows)
    )
    interest_rate = np.clip(np.round(rate, 1), 9.0, 130.0)

    dti = np.clip(rng.beta(2.2, 5.0, rows) + 0.04 * num_credit_lines, 0.0, 0.95).round(3)

    # Lenders size loans to affordability: most repayments fit within a share of
    # the income left after existing debt, but a tail of applicants stretch.
    affordable_share = 0.10 + rng.beta(2.0, 4.0, rows) * 0.9
    max_payment = monthly_income * np.maximum(1.0 - dti, 0.05) * affordable_share
    payment_per_naira = monthly_instalment(np.ones(rows), interest_rate, term)
    loan_amount = np.clip(
        np.round(np.minimum(loan_amount, max_payment / payment_per_naira), -3),
        10_000,
        2_000_000_000,
    )

    has_mortgage = np.where(
        rng.uniform(size=rows) < np.where(monthly_income > 1_000_000, 0.12, 0.02), "Yes", "No"
    )
    has_guarantor = np.where(
        rng.uniform(size=rows) < np.where(employment == "Civil Servant", 0.35, 0.50), "Yes", "No"
    )

    marital = np.where(
        age < 27,
        rng.choice(MARITAL_STATUSES, rows, p=(0.78, 0.20, 0.01, 0.01)),
        rng.choice(MARITAL_STATUSES, rows, p=(0.20, 0.68, 0.06, 0.06)),
    )
    has_dependents = np.where(
        rng.uniform(size=rows) < np.where(marital == "Single", 0.25, 0.80), "Yes", "No"
    )

    frame = pd.DataFrame(
        {
            "LoanID": [f"NG{index:07d}" for index in range(rows)],
            "Age": age,
            "Income": income,
            "LoanAmount": loan_amount,
            "CreditScore": credit_score,
            "MonthsEmployed": months_employed,
            "NumCreditLines": num_credit_lines,
            "InterestRate": interest_rate,
            "LoanTerm": term,
            "DTIRatio": dti,
            "Education": education,
            "EmploymentType": employment,
            "MaritalStatus": marital,
            "HasMortgage": has_mortgage,
            "HasDependents": has_dependents,
            "LoanPurpose": purpose,
            "HasCoSigner": has_guarantor,
        }
    )

    logit = _default_logit(frame)
    intercept = _calibrate_intercept(logit, default_rate)
    probability = 1.0 / (1.0 + np.exp(-(logit + intercept)))
    frame["Default"] = (rng.uniform(size=rows) < probability).astype(int)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--default-rate", type=float, default=TARGET_DEFAULT_RATE)
    parser.add_argument("--out", type=Path, default=config.DATA_PATH)
    args = parser.parse_args(argv)

    frame = generate(args.rows, args.seed, args.default_rate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(
        f"Wrote {len(frame):,} synthetic Nigerian loans to {args.out} "
        f"(default rate {frame['Default'].mean():.1%})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
