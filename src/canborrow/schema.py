"""Input validation.

The previous implementation substituted a default for every missing field, so a
mistyped CSV header produced hundreds of confident predictions about an
applicant who did not exist. Nothing here has a default: a field is either
supplied and valid, or the record is rejected with an explicit reason.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from . import policy

FieldKind = Literal["int", "float", "choice", "binary"]

EDUCATION_LEVELS: tuple[str, ...] = ("High School", "Bachelor's", "Master's", "PhD")
EMPLOYMENT_TYPES: tuple[str, ...] = ("Full-time", "Part-time", "Self-employed", "Unemployed")
LOAN_PURPOSES: tuple[str, ...] = ("Auto", "Business", "Education", "Home", "Other")
MARITAL_STATUSES: tuple[str, ...] = ("Divorced", "Married", "Single")

TRUE_TOKENS = {"yes", "y", "true", "t", "1"}
FALSE_TOKENS = {"no", "n", "false", "f", "0"}


class ValidationError(ValueError):
    """Raised when a record cannot be scored as supplied."""

    def __init__(self, errors: Sequence[str]) -> None:
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: FieldKind
    description: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    scored: bool = True

    def bounds_text(self) -> str:
        if self.choices:
            return "one of " + ", ".join(repr(choice) for choice in self.choices)
        if self.kind == "binary":
            return "Yes or No"
        low = "-inf" if self.minimum is None else f"{self.minimum:g}"
        high = "inf" if self.maximum is None else f"{self.maximum:g}"
        return f"between {low} and {high}"


#: Ranges are underwriting-plausible, not merely type-safe. A credit score of
#: 9999 or a 900-month term is a data error and is rejected rather than scored.
FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("Age", "int", "Applicant age in years", 18, 100),
    FieldSpec("Income", "float", "Gross annual income", 1_000, 10_000_000),
    FieldSpec("LoanAmount", "float", "Requested principal", 500, 5_000_000),
    FieldSpec("CreditScore", "int", "Bureau score", 300, 850),
    FieldSpec("MonthsEmployed", "int", "Tenure with current employer", 0, 600),
    FieldSpec("NumCreditLines", "int", "Open credit lines", 0, 50),
    FieldSpec("InterestRate", "float", "Annual percentage rate", 0.0, 60.0),
    FieldSpec("LoanTerm", "int", "Term in months", 1, 480),
    FieldSpec("DTIRatio", "float", "Debt-to-income ratio as a fraction", 0.0, 1.0),
    FieldSpec("Education", "choice", "Highest attainment", choices=EDUCATION_LEVELS),
    FieldSpec("EmploymentType", "choice", "Employment category", choices=EMPLOYMENT_TYPES),
    FieldSpec("LoanPurpose", "choice", "Stated purpose", choices=LOAN_PURPOSES),
    FieldSpec("HasMortgage", "binary", "Existing mortgage"),
    FieldSpec("HasCoSigner", "binary", "Co-signer on the application"),
    # Collected for disparate-impact monitoring only. `scored=False` keeps these
    # out of the model matrix; see canborrow.policy.
    FieldSpec(
        "MaritalStatus",
        "choice",
        "Collected for fair-lending monitoring only; never scored",
        choices=MARITAL_STATUSES,
        scored=False,
    ),
    FieldSpec(
        "HasDependents",
        "binary",
        "Collected for fair-lending monitoring only; never scored",
        scored=False,
    ),
)

SPECS_BY_NAME: dict[str, FieldSpec] = {spec.name: spec for spec in FIELD_SPECS}

#: Fields the estimator consumes. Required on every request.
SCORED_FIELDS: tuple[str, ...] = tuple(spec.name for spec in FIELD_SPECS if spec.scored)

#: Fields accepted and retained for monitoring, but optional and never scored.
MONITORING_FIELDS: tuple[str, ...] = tuple(
    spec.name for spec in FIELD_SPECS if not spec.scored
)


def _coerce_number(value: Any, spec: FieldSpec) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{spec.name} must be numeric, received a boolean")
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("$", "").rstrip("%")
        if not text:
            raise ValueError(f"{spec.name} is empty")
        number = float(text)
    else:
        number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{spec.name} must be a finite number")
    return number


def _validate_field(value: Any, spec: FieldSpec) -> Any:
    if spec.kind in ("int", "float"):
        number = _coerce_number(value, spec)
        if spec.minimum is not None and number < spec.minimum:
            raise ValueError(f"{spec.name} must be {spec.bounds_text()} (got {number:g})")
        if spec.maximum is not None and number > spec.maximum:
            raise ValueError(f"{spec.name} must be {spec.bounds_text()} (got {number:g})")
        return int(round(number)) if spec.kind == "int" else number

    if spec.kind == "binary":
        token = str(value).strip().lower()
        if token in TRUE_TOKENS:
            return 1
        if token in FALSE_TOKENS:
            return 0
        raise ValueError(f"{spec.name} must be {spec.bounds_text()} (got {value!r})")

    token = str(value).strip()
    for choice in spec.choices:
        if token.casefold() == choice.casefold():
            return choice
    raise ValueError(f"{spec.name} must be {spec.bounds_text()} (got {value!r})")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN, e.g. from pandas
        return True
    return isinstance(value, str) and not value.strip()


@dataclass(frozen=True)
class ValidatedRecord:
    """A record that is safe to score."""

    features: dict[str, Any]
    monitoring: dict[str, Any]
    record_id: str | None = None

    def merged(self) -> dict[str, Any]:
        return {**self.features, **self.monitoring}


def validate_record(raw: Any, record_id: str | None = None) -> ValidatedRecord:
    """Validate one applicant payload.

    Raises:
        ValidationError: with one message per offending field. All fields are
            checked before raising so a caller sees every problem at once.
    """
    if not isinstance(raw, dict):
        raise ValidationError(["Record must be a JSON object"])

    lookup = {str(key).strip(): value for key, value in raw.items()}
    errors: list[str] = []
    features: dict[str, Any] = {}
    monitoring: dict[str, Any] = {}

    for spec in FIELD_SPECS:
        present = spec.name in lookup and not _is_missing(lookup[spec.name])
        if not present:
            if spec.scored:
                errors.append(f"{spec.name} is required ({spec.description})")
            continue
        try:
            value = _validate_field(lookup[spec.name], spec)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if spec.scored:
            features[spec.name] = value
        else:
            monitoring[spec.name] = value

    if errors:
        raise ValidationError(errors)

    identifier = record_id
    if identifier is None:
        candidate = lookup.get("LoanID")
        identifier = None if _is_missing(candidate) else str(candidate).strip()

    return ValidatedRecord(features=features, monitoring=monitoring, record_id=identifier)


def validate_many(
    records: Iterable[Any],
) -> tuple[list[ValidatedRecord], list[dict[str, Any]]]:
    """Validate a batch, returning the valid records and a per-row error report.

    A bad row never contaminates the batch and never disappears silently: it is
    reported with its original index.
    """
    valid: list[ValidatedRecord] = []
    failures: list[dict[str, Any]] = []
    for index, raw in enumerate(records):
        try:
            valid.append(validate_record(raw))
        except ValidationError as exc:
            identifier = None
            if isinstance(raw, dict):
                candidate = raw.get("LoanID")
                identifier = None if _is_missing(candidate) else str(candidate)
            failures.append({"row": index, "id": identifier, "errors": exc.errors})
    return valid, failures


def input_contract() -> list[dict[str, Any]]:
    """Machine-readable description of the request contract, served by the API."""
    return [
        {
            "name": spec.name,
            "kind": spec.kind,
            "required": spec.scored,
            "scored": spec.scored,
            "description": spec.description,
            "constraint": spec.bounds_text(),
        }
        for spec in FIELD_SPECS
    ]


# Guard against an excluded attribute being marked scorable by a future edit.
policy.assert_no_prohibited_features(SCORED_FIELDS)
