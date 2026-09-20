# Model Card - Can I borrow.ai loan default risk

**Version:** `20260910T150046Z`  
**Trained:** 20260910T150046Z  
**Dataset:** `C:\Users\user\Documents\pj\Loan_default.csv` (255,347 rows, 11.61% default rate)  
**Data SHA-256:** `1d7556a9071e7f9e872dc05a0cad174229fb1164b1cf3470ad35eed195c24278`

## Intended use

Decision support for consumer loan underwriting: it ranks and prices default
risk. It is not an automated approval system and must not be the sole basis
for an adverse action.

## Known limitations

- No date column found; using a stratified random split. Out-of-time validation is not possible with this dataset, so reported metrics are optimistic by an unquantifiable margin. Capture an origination date before relying on these numbers.
- Cost ratios used to select the decision threshold are placeholders (FN:FP = 10:1). Replace with validated net-loss estimates before production use.
- Trained on a single static extract; no vintage or macroeconomic controls.

## Fair lending

Excluded from the model matrix: MaritalStatus, HasDependents (prohibited bases under ECOA / Regulation B).

- **Age** - Retained under the Regulation B empirically-derived-scoring exception. Requires that the system be demonstrably and statistically sound and that age never be scored to the detriment of applicants aged 62 or older. Drop this feature if that evidence cannot be produced.
- **Education** - Retained as a proxy for earnings capacity. Monitored for disparate impact because educational attainment correlates with protected characteristics.

## Performance (held-out test cohort)

| Model | AP | ROC-AUC | KS | Brier | ECE | Threshold | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.3321 | 0.7591 | 0.3859 | 0.0906 | 0.0049 | 0.085 | 0.190 | 0.808 |
| LightGBM | 0.3292 | 0.7570 | 0.3824 | 0.0908 | 0.0043 | 0.085 | 0.192 | 0.800 |

## Fair-lending screen

- **Logistic Regression**: review_required; flagged segments: {'Age': ['25-34', '35-44', '45-54', '<25'], 'EmploymentType': ['Unemployed']}
- **LightGBM**: review_required; flagged segments: {'Age': ['25-34', '35-44', '45-54', '<25'], 'EmploymentType': ['Unemployed']}

## Reproduction

```bash
python -m canborrow.training.train --promote
```

Library versions are recorded in `manifest.json` beside the artifacts.
