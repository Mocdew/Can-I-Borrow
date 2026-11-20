"""Fair-lending feature policy.

This module is the single place where "may this attribute influence a credit
decision?" is answered. It is enforced by an assertion in the training pipeline
and by a unit test, so a prohibited attribute cannot re-enter the model matrix
by accident.

Legal context (Nigeria). Nigeria has no single statute equivalent to the US
Equal Credit Opportunity Act. The relevant obligations come from:

* the 1999 Constitution (section 42), which prohibits discrimination on
  grounds such as sex, ethnic group, place of origin, religion and community;
* the CBN Consumer Protection Framework and CBN Consumer Protection
  Regulations, which require banks and other CBN-regulated lenders to treat
  customers fairly and without discrimination;
* the Federal Competition and Consumer Protection Act 2018 and the FCCPC's
  rules for digital, online and non-traditional consumer lenders;
* the Nigeria Data Protection Act 2023, which governs the personal data used
  for scoring and gives applicants rights over decisions made solely by
  automated processing;
* the Credit Reporting Act 2017, which governs the use of bureau data.

Marital status and dependants are excluded as fair-treatment practice: they
say nothing legitimate about ability to repay and act as proxies for sex.
This is engineering guidance, not legal advice; confirm with counsel before
deployment.
"""

from __future__ import annotations

from collections.abc import Iterable

#: Attributes that must never reach the model matrix, at any stage.
EXCLUDED_FROM_MODEL: tuple[str, ...] = ("MaritalStatus", "HasDependents")

#: Attributes retained in the model, each with a written justification that
#: belongs in the model card and in any regulatory file.
RETAINED_WITH_JUSTIFICATION: dict[str, str] = {
    "Age": (
        "Retained because age bounds the repayment horizon (for example, civil "
        "servants retire at 60 or after 35 years of service). Must be shown to be "
        "statistically sound and must not be used to treat older or younger "
        "applicants unfairly under CBN fair-treatment rules. Monitored by age band; "
        "drop this feature if that evidence cannot be produced."
    ),
    "Education": (
        "Retained as a proxy for earnings capacity. Monitored for disparate impact "
        "because educational attainment correlates with protected characteristics."
    ),
}

#: Attributes captured on every request for disparate-impact testing but never
#: passed to the estimator. You need these to measure fairness; you must not
#: score on them.
MONITORED_ATTRIBUTES: tuple[str, ...] = (
    "Age",
    "MaritalStatus",
    "HasDependents",
    "Education",
    "EmploymentType",
)

#: Minimum selection-rate ratio before a segment is flagged (the "four-fifths
#: rule", borrowed from US practice purely as a screening heuristic; it has no
#: legal status in Nigeria and is not a safe harbour).
SELECTION_RATE_RATIO_FLOOR = 0.80


class PolicyViolation(RuntimeError):
    """Raised when an excluded attribute reaches the model matrix."""


def assert_no_prohibited_features(feature_names: Iterable[str]) -> None:
    """Fail loudly if an excluded attribute appears among model features.

    Matching is on the base column name, so one-hot expansions such as
    ``MaritalStatus_Married`` are caught as well as the bare column.
    """
    offenders = sorted(
        {
            name
            for name in feature_names
            for excluded in EXCLUDED_FROM_MODEL
            if name == excluded or name.startswith(f"{excluded}_")
        }
    )
    if offenders:
        raise PolicyViolation(
            "Prohibited attributes present in the model matrix: "
            + ", ".join(offenders)
            + ". See canborrow.policy for the applicable fair-lending rules."
        )
