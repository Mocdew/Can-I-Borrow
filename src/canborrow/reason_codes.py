"""Adverse-action reason codes.

The previous `_generate_key_factors` was sixteen hardcoded `if` statements on
raw thresholds, presented in the UI as the model's reasoning. It was not: a
gradient-boosted prediction driven by an interaction the trees found was
explained by a rule about whether income exceeded a fixed amount. A declined
applicant received an explanation that was fiction, which breaches the CBN and
FCCPC requirement to treat and inform customers fairly, and the NDPA right to
meaningful information about automated decisions.

Explanations are now derived from exact additive attributions (see
`canborrow.explain`) and rendered through this fixed vocabulary, so the same
driver always produces the same code and the same wording.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReasonCode:
    code: str
    adverse: str
    favourable: str


#: Stable code -> wording map. Codes must never be reused for a different
#: meaning; retire one and add a new code instead, or historical adverse-action
#: notices stop matching what was actually sent.
REASON_CODES: dict[str, ReasonCode] = {
    "CreditScore": ReasonCode(
        "R01",
        "Credit bureau score below the level supported for this product",
        "Strong credit bureau score",
    ),
    "CreditScoreBand": ReasonCode(
        "R01",
        "Credit bureau score below the level supported for this product",
        "Strong credit bureau score",
    ),
    "PaymentToIncome": ReasonCode(
        "R02",
        "Proposed monthly payment is high relative to monthly income",
        "Proposed monthly payment is comfortable relative to income",
    ),
    "MonthlyPayment": ReasonCode(
        "R02",
        "Proposed monthly payment is high relative to monthly income",
        "Proposed monthly payment is comfortable relative to income",
    ),
    "DTIRatio": ReasonCode(
        "R03",
        "Existing debt obligations are high relative to income",
        "Existing debt obligations leave ample capacity",
    ),
    "ResidualMonthlyIncome": ReasonCode(
        "R04",
        "Insufficient income remaining after existing and proposed obligations",
        "Substantial income remaining after existing and proposed obligations",
    ),
    "Income": ReasonCode(
        "R05",
        "Stated income is low relative to the amount requested",
        "Stated income comfortably supports the amount requested",
    ),
    "LoanToIncome": ReasonCode(
        "R06",
        "Amount requested is large relative to annual income",
        "Amount requested is modest relative to annual income",
    ),
    "LoanAmount": ReasonCode(
        "R06",
        "Amount requested is large relative to annual income",
        "Amount requested is modest relative to annual income",
    ),
    "InterestRate": ReasonCode(
        "R07",
        "Priced interest rate materially increases the repayment burden",
        "Priced interest rate keeps the repayment burden low",
    ),
    "TotalInterestBurden": ReasonCode(
        "R07",
        "Priced interest rate materially increases the repayment burden",
        "Priced interest rate keeps the repayment burden low",
    ),
    "MonthsEmployed": ReasonCode(
        "R08",
        "Length of employment is short",
        "Length of employment indicates stable income",
    ),
    "EmploymentYears": ReasonCode(
        "R08",
        "Length of employment is short",
        "Length of employment indicates stable income",
    ),
    "EmploymentType": ReasonCode(
        "R09",
        "Employment category is associated with less predictable income",
        "Employment category is associated with predictable income",
    ),
    "NumCreditLines": ReasonCode(
        "R10",
        "Number of open credit lines relative to capacity",
        "Number of open credit lines relative to capacity",
    ),
    "LoanPerCreditLine": ReasonCode(
        "R10",
        "Number of open credit lines relative to capacity",
        "Number of open credit lines relative to capacity",
    ),
    "IncomePerCreditLine": ReasonCode(
        "R10",
        "Number of open credit lines relative to capacity",
        "Number of open credit lines relative to capacity",
    ),
    "HasCoSigner": ReasonCode(
        "R11",
        "No guarantor supporting the application",
        "Guarantor provides a secondary source of repayment",
    ),
    "HasMortgage": ReasonCode(
        "R12",
        "Existing mortgage or housing-loan obligation",
        "Mortgage or housing-loan history supports the profile",
    ),
    "LoanTerm": ReasonCode(
        "R13",
        "Requested term increases total exposure",
        "Requested term limits total exposure",
    ),
    "LoanPurpose": ReasonCode(
        "R14",
        "Stated purpose is associated with elevated loss rates",
        "Stated purpose is associated with lower loss rates",
    ),
    "Education": ReasonCode(
        "R15",
        "Reported attainment relative to earnings capacity",
        "Reported attainment relative to earnings capacity",
    ),
    "Age": ReasonCode(
        "R16",
        "Applicant profile relative to the scored population",
        "Applicant profile relative to the scored population",
    ),
}

FALLBACK = ReasonCode(
    "R99",
    "Combination of application characteristics",
    "Combination of application characteristics",
)


def lookup(feature: str) -> ReasonCode:
    return REASON_CODES.get(feature, FALLBACK)


def render(feature: str, increases_risk: bool) -> tuple[str, str]:
    """Return the (code, wording) pair for a signed contribution."""
    reason = lookup(feature)
    return reason.code, (reason.adverse if increases_risk else reason.favourable)
