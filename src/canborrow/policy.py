"""Fair-lending feature policy.

This module is the single place where "may this attribute influence a credit
decision?" is answered. It is enforced by an assertion in the training pipeline
and by a unit test, so a prohibited attribute cannot re-enter the model matrix
by accident.

Legal context (US ECOA / Regulation B; analogous rules exist in the UK and EU):
marital status and familial status are prohibited bases for credit decisions.
Age is a prohibited basis with a narrow exception for empirically derived,
demonstrably sound scoring systems.
"""

from __future__ import annotations

from collections.abc import Iterable

#: Attributes that must never reach the model matrix, at any stage.
EXCLUDED_FROM_MODEL: tuple[str, ...] = ("MaritalStatus", "HasDependents")

#: Attributes retained in the model, each with a written justification that
#: belongs in the model card and in any regulatory file.
RETAINED_WITH_JUSTIFICATION: dict[str, str] = {
    "Age": (
        "Retained under the Regulation B empirically-derived-scoring exception. "
        "Requires that the system be demonstrably and statistically sound and that "
        "age never be scored to the detriment of applicants aged 62 or older. "
        "Drop this feature if that evidence cannot be produced."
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
#: rule" adopted from EEOC guidance as a screening heuristic, not a safe harbour).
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
