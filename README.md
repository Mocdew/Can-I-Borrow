# Can I borrow.ai

Consumer loan default risk scoring: calibrated probability estimates, a cost-tuned
decision threshold, and per-applicant adverse-action reason codes derived from model
attributions.

The system comprises a training pipeline that produces versioned, auditable model
artifacts, a Flask service that scores applications against a promoted artifact, and a
browser interface for single-applicant assessment, sensitivity analysis and portfolio
scoring.

**Intended use.** Decision support for consumer loan underwriting. The service ranks and
prices default risk to inform a human underwriter.

**Out of scope.** This is not an automated approval system. It must not be the sole basis
for an adverse action, and the limitations in [Limitations](#limitations) are material to
any deployment decision.

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Validation results](#validation-results)
- [Model governance](#model-governance)
- [Limitations](#limitations)
- [HTTP API](#http-api)
- [Web interface](#web-interface)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Development](#development)
- [Deployment](#deployment)
- [License](#license)

---

## Requirements

| Component | Version |
| --- | --- |
| Python | 3.11 or later |
| scikit-learn | 1.9.0 |
| LightGBM | 4.7.0 |
| pandas | 3.0.5 |
| NumPy | 2.5.2 |
| Flask | 3.1.3 |

Dependencies are pinned to exact versions in `requirements.txt` and `pyproject.toml`.
Pinning is deliberate: floating version ranges previously allowed artifacts serialized
under one scikit-learn release to be deserialized under another, which raises
`InconsistentVersionWarning` and provides no guarantee of numerical equivalence.

The training dataset (`Loan_default.csv`, 255,347 records) is not distributed with the
repository. Set `CANBORROW_DATA` to its location, or place it in the project root.

---

## Installation

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements-dev.txt
```

Using `pip` directly:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

---

## Usage

### Train and promote a model version

A trained artifact is required before the service can start.

```bash
python -m canborrow.training.train --promote
```

The command fits both models, calibrates them, selects a decision threshold, evaluates on
a held-out test cohort, runs the fair-lending screen, and writes a versioned artifact
directory containing the model bundles, a manifest and a model card.

Training and promotion are separate decisions. Omit `--promote` to build a version without
directing the service at it, then promote it explicitly after review:

```bash
python -c "from canborrow.bundle import promote; promote('20260910T150046Z')"
```

Useful options:

| Option | Purpose |
| --- | --- |
| `--data PATH` | Training CSV (defaults to `CANBORROW_DATA`) |
| `--models` | Subset of `logistic_regression`, `lightgbm` |
| `--sample N` | Train on a random subsample, for a fast smoke run |
| `--fn-cost`, `--fp-cost` | Relative cost of a false negative and false positive |
| `--seed` | Split and estimator seed |

### Run the service

```bash
python run_app.py
```

Serves on `http://127.0.0.1:5000` through `waitress` when available, falling back to the
Flask development server.

### Run the test suite

```bash
python -m pytest
```

93 tests. The suite trains a small model on synthetic data rather than asserting against
checked-in artifacts, so it validates the pipeline rather than a frozen set of
predictions.

---

## Architecture

```mermaid
graph TD
    User([Browser]) <-->|JSON| API[Flask service - canborrow.api.app]

    subgraph Serving
        API --> Schema[schema.py - validation]
        Schema --> Predictor[predictor.py]
        Predictor --> Bundle[(Versioned ModelBundle)]
        Bundle --> Pre[features.py - fitted preprocessor]
        Pre --> Est[Estimator]
        Est --> Cal[Calibrator]
        Cal --> Policy[thresholds.py - decision and tiers]
        Predictor --> Explain[explain.py - exact attributions]
        Explain --> Codes[reason_codes.py]
        Predictor --> Monitor[monitoring.py - score log, PSI]
    end

    subgraph Training
        Train[training/train.py] --> Bundle
        Train --> Fair[training/fairness.py]
        Train --> Manifest[(manifest.json, MODEL_CARD.md)]
    end
```

A `ModelBundle` is a single serialized object containing everything required to score,
explain and audit one model version: the fitted preprocessor, the estimator, the
calibrator, the decision policy, the evaluation results and the provenance record. The
serving layer loads a bundle; it never assembles one. Consequently, training and serving
cannot disagree about feature construction.

---

## Methodology

### Calibration

Both models are trained at natural prevalence, without class weighting, and calibrated
afterwards.

Class weighting and `scale_pos_weight` shift the intercept. They improve minority-class
recall, but the resulting score is no longer an estimate of probability, and any downstream
artefact that treats it as one — a percentage shown to a user, a fixed risk tier, a pricing
input — becomes incorrect by roughly the weighting factor. Class imbalance is therefore
handled at the decision threshold, where it does not distort the score.

The calibrator is selected between isotonic regression and Platt scaling by Brier score,
fitted on a calibration partition the classifier has never seen, with method selection
performed on a further disjoint slice.

### Decision policy

The decision threshold is a versioned artifact, stored in the bundle and versioned
separately from the model weights. It is selected on validation data by minimum expected
cost, with a default false-negative to false-positive ratio of 10:1.

Risk tiers are expressed as multiples of the observed base rate (0.5×, 1×, 2×) rather than
fixed cutoffs. An absolute cutoff encodes an assumption about prevalence that ceases to
hold when the portfolio mix or the calibration changes.

### Feature engineering

Affordability ratios are computed inside the fitted pipeline and supplied to the estimator:
amortized monthly instalment, payment-to-income, loan-to-income, total interest burden,
residual monthly income, per-credit-line leverage and credit-score band.

Categorical variables are fully one-hot encoded with no dropped reference level, so an
unrecognised category maps to an all-zero group that is distinguishable from the baseline
category.

### Monotonicity

The gradient-boosted model is constrained to be monotone in the directions an underwriter
would expect: risk decreases with credit score, income, employment tenure and residual
income, and increases with interest rate, loan amount, debt-to-income and payment burden.

The constraints are enforced in the estimator and verified by test. They are also what makes
the sensitivity view in the interface defensible, since the plotted response curve cannot
reverse direction.

### Evaluation

Reported metrics are average precision, ROC-AUC, Kolmogorov–Smirnov statistic, Brier score
and expected calibration error, together with precision and recall at the selected
threshold.

At a base rate of 11.6%, accuracy is not an informative measure: a model that predicts no
defaults scores 88.4%.

---

## Validation results

Held-out test cohort of 51,070 records (partition sizes: 163,421 fit / 40,856 calibration /
51,070 test; stratified, seed 42).

| Model | AP | ROC-AUC | KS | Brier | ECE | Threshold | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.332 | 0.759 | 0.386 | 0.0906 | 0.0049 | 0.085 | 0.190 | 0.808 |
| LightGBM | 0.329 | 0.757 | 0.382 | 0.0908 | 0.0043 | 0.085 | 0.192 | 0.800 |

Calibration check on the same cohort:

| Model | Mean predicted | Observed | Ratio |
| --- | --- | --- | --- |
| Logistic Regression | 0.1170 | 0.1161 | 1.008 |
| LightGBM | 0.1170 | 0.1161 | 1.008 |

Each training run regenerates these figures into `artifacts/<version>/manifest.json` and
`MODEL_CARD.md`.

---

## Model governance

### Excluded attributes

`MaritalStatus` and `HasDependents` are excluded from the model matrix. Both are prohibited
bases for credit decisions under the Equal Credit Opportunity Act and Regulation B.

The attributes are still accepted by the API and retained separately from the feature
vector, because measuring disparate impact requires the attributes that must not be scored.
A policy assertion in `canborrow/policy.py` is applied at three points in the pipeline, and
a unit test prevents either attribute re-entering the feature set.

`Age` and `Education` are retained with written justifications recorded in
`canborrow/policy.py` and reproduced in the generated model card. `Age` is retained under
the Regulation B empirically-derived-scoring exception, which imposes conditions that must
be evidenced before deployment.

### Disparate-impact screening

Every training run produces a segment report covering approval rate, true and false positive
rate gaps, and a four-fifths selection-rate screen across the monitored attributes. Flagged
segments are logged as warnings and recorded in the manifest and model card.

The four-fifths rule is applied here as a screening heuristic that identifies segments for
review. It is not a safe harbour.

### Adverse-action reason codes

Reason codes are derived from exact additive attributions — LightGBM's internal TreeSHAP
implementation for the gradient-boosted model, and closed-form coefficient contributions for
the linear model — mapped through a fixed code vocabulary in `canborrow/reason_codes.py`.

Attributions are additive in the model's log-odds output space. They describe the model's
computation, not causation, and the API labels them accordingly.

---

## Limitations

**Out-of-time validation is not possible with this dataset.** No date column exists, so a
chronological split cannot be constructed. Consumer credit performance moves with the
macroeconomic cycle, which means a random split systematically overstates forward
performance by a margin that cannot be quantified from the data alone. Capturing an
origination date is a prerequisite for relying on these figures. The training pipeline emits
a warning to this effect on every run.

**Cost ratios are placeholders.** The 10:1 false-negative to false-positive ratio used to
select the threshold must be replaced with validated net-loss estimates incorporating
exposure at default, loss given default, foregone contribution margin, manual review cost
and capital constraints.

**Single static extract.** The models are trained on one snapshot, with no vintage controls
and no macroeconomic covariates.

**Age is a dominant feature.** In the current LightGBM artifact, `Age` accounts for the
largest share of mean absolute attribution, and the fair-lending screen flags several age
bands. This warrants review before deployment.

---

## HTTP API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness, including a canary scoring check |
| `GET` | `/api/contract` | Machine-readable input contract |
| `GET` | `/api/model-info?model=` | Version, decision policy, test metrics, attribution-based importances |
| `GET` | `/api/sample-records` | Sample records for the interface |
| `POST` | `/api/predict` | Score a single applicant |
| `POST` | `/api/predict-batch` | Score a batch (JSON records or CSV upload) |
| `GET` | `/api/monitoring/drift` | Population Stability Index of recent traffic against the training distribution |

### Error contract

Errors carry a stable machine-readable code and an appropriate status:

```json
{
  "status": "error",
  "error": {
    "code": "validation_failed",
    "message": "Input validation failed",
    "details": ["CreditScore must be between 300 and 850 (got 9999)"]
  }
}
```

| Status | Condition |
| --- | --- |
| `422` | A required field is missing, or a value is outside its permitted range |
| `413` | Batch exceeds `CANBORROW_MAX_BATCH_ROWS`; the request is refused, never truncated |
| `404` | The requested model is not loaded; no substitute model is returned |
| `429` | Per-client rate limit exceeded |
| `503` | No promoted model version is available |

No field has a default value. A record that omits a required field is rejected rather than
scored against a substituted value.

### Example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"model_type":"lightgbm","Age":42,"Income":85000,"LoanAmount":35000,
       "CreditScore":710,"MonthsEmployed":64,"NumCreditLines":3,
       "InterestRate":8.5,"LoanTerm":36,"DTIRatio":0.28,
       "Education":"Bachelor'"'"'s","EmploymentType":"Full-time",
       "LoanPurpose":"Home","HasMortgage":"No","HasCoSigner":"No"}'
```

---

## Web interface

Four views: applicant assessment, what-if sensitivity, portfolio scoring, and model card.

The design system is defined in `static/css/styles.css` as a single set of tokens — one type
scale, one label treatment, one elevation model, one motion system — from which all
components compose.

Principles applied:

- No applicant is scored until the operator requests it. The assessment view opens on an
  empty state, so a displayed verdict always corresponds to a deliberate action.
- The calibrated probability is the dominant element of the result panel, annotated with its
  multiple of the portfolio base rate and positioned on a scale that marks where the base
  rate falls. A probability presented without that reference is not interpretable.
- The result panel is pinned alongside the form on wide viewports, so an input change and
  its effect are visible simultaneously.
- The sensitivity view plots the model's response across the full range of the selected
  variable, sampled in a single batch request, rather than reporting a single point estimate.
- Reason codes are rendered with magnitude bars proportional to each attribution, so the list
  reads as a ranking.
- Validation failures are rendered against the control that produced them, with focus moved
  to the first affected field.
- Rejected batch rows are reported with their line numbers.

Accessibility: ARIA tablist with arrow-key navigation, labelled controls throughout,
`aria-live` regions on both result readouts, a single visible focus treatment, 44px minimum
touch targets below 720px, and `prefers-reduced-motion` honoured for all animation.

---

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `CANBORROW_DATA` | `./Loan_default.csv` | Training and reference dataset |
| `CANBORROW_ARTIFACTS` | `./artifacts` | Versioned model bundle directory |
| `CANBORROW_MODEL_VERSION` | `latest` | Version to serve |
| `CANBORROW_DEFAULT_MODEL` | `lightgbm` | Model used when a request specifies none |
| `CANBORROW_CORS_ORIGINS` | *(unset)* | Comma-separated allowed origins; same-origin only when unset |
| `CANBORROW_RATE_LIMIT` | `120` | Requests per minute per client (`0` disables) |
| `CANBORROW_MAX_BATCH_ROWS` | `5000` | Batch size ceiling |
| `CANBORROW_MAX_UPLOAD_BYTES` | `16777216` | Upload size ceiling |
| `CANBORROW_SCORE_LOG` | `./artifacts/scores.jsonl` | Scored-request log used for drift analysis |
| `CANBORROW_EXPOSE_ERRORS` | `0` | Return exception detail to clients (development only) |
| `CANBORROW_DEV` | `0` | Reload Jinja templates on change (development only) |

---

## Project structure

```
src/canborrow/
  config.py          Paths, cost parameters, tier definitions
  policy.py          Fair-lending feature policy and enforcement
  schema.py          Input validation
  features.py        Engineered features, fitted encoders, monotone directions
  metrics.py         Average precision, KS, Brier, calibration diagnostics
  thresholds.py      Cost-optimal threshold selection, prevalence-anchored tiers
  explain.py         Exact additive attributions
  reason_codes.py    Adverse-action code vocabulary
  bundle.py          Versioned artifacts, manifest, promotion
  data.py            Dataset loading and three-way partitioning
  monitoring.py      Score log and PSI drift analysis
  predictor.py       Serving orchestration
  training/
    train.py         Training CLI
    fairness.py      Disparate-impact screening
  api/
    app.py           Flask application factory and routes
    errors.py        Structured error handling
    ratelimit.py     Per-client sliding-window limiter
templates/           Interface markup
static/              Stylesheet and application script
tests/               93 tests
```

---

## Development

```bash
python -m pytest                                  # test suite
ruff check src tests app.py run_app.py            # lint
```

Lint configuration is in `pyproject.toml`. Three rules are disabled, each with a recorded
reason: `N803` and `N806` for feature-matrix variables (`X`, `X_train`), where the
conventional capitalisation is clearer than snake_case, and `N818` for the `PolicyViolation`
exception name.

Set `CANBORROW_DEV=1` during interface work to enable Jinja template reloading; without it,
template changes require a service restart.

---

## Deployment

- `app.py` exposes a WSGI application. Serve it with `waitress` or `gunicorn`. The
  development server binds to loopback and does not enable the Werkzeug debugger.
- Place authentication and TLS termination in front of the service. It scores credit
  applications and implements neither.
- Model artifacts are build outputs and are excluded from version control. Publish them to a
  model registry or object store, and promote a version explicitly.
- Pin the exact Python, scikit-learn, LightGBM, NumPy and joblib versions in the deployment
  image to match those recorded in the artifact manifest.
- `Loan_default.csv` is excluded from version control. If it is already tracked, remove it
  with `git rm --cached Loan_default.csv`.

Recommended promotion sequence: review the manifest and model card, run the test suite
against the candidate version, deploy to staging, compare shadow predictions against the
incumbent, then promote with a documented rollback path.

---

## License

No license is currently declared for this repository. A license should be added before the
code is distributed or published.
