"""Training entry point.

    python -m canborrow.training.train --promote

Design decisions worth stating explicitly, because each reverses something the
previous pipeline did:

1. **Train at natural prevalence.** The old models used
   ``class_weight='balanced'`` and ``scale_pos_weight~=7.6``. Both shift the
   intercept, which is why the previous artifacts predicted a mean default
   probability above 0.40 against an observed rate of 0.116. Imbalance is
   handled at the decision threshold, where it belongs, so the score keeps its
   meaning as a probability.
2. **Calibrate on data neither the classifier nor the calibrator selection has
   seen.** The calibration pool is split so the method (isotonic vs. Platt) is
   chosen on one half and the threshold tuned on the other.
3. **Constrain the gradient booster to be monotone** in the quantities an
   underwriter would expect, so the what-if simulator cannot show risk falling
   as the interest rate rises.
4. **Record everything.** Data hash, split seeds, library versions, metrics,
   fairness report and decision policy go into a manifest beside the artifact.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from inspect import signature
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .. import bundle as bundle_module
from .. import config, data, metrics, policy, thresholds
from ..explain import Attributor
from ..features import build_preprocessor, monotone_constraint_vector
from ..predictor import DISPLAY_NAMES
from .fairness import segment_report

LOGGER = logging.getLogger("canborrow.train")

CALIBRATION_METHODS = ("isotonic", "sigmoid")
IMPORTANCE_SAMPLE = 5_000


def _calibrator(estimator: Any, method: str) -> CalibratedClassifierCV:
    """Wrap an already-fitted estimator for post-hoc calibration.

    ``cv='prefit'`` was removed in scikit-learn 1.8 in favour of
    ``FrozenEstimator``; both spellings are supported so the pipeline runs on
    either side of that change.
    """
    try:
        from sklearn.frozen import FrozenEstimator

        return CalibratedClassifierCV(FrozenEstimator(estimator), method=method)
    except ImportError:  # scikit-learn < 1.6
        return CalibratedClassifierCV(estimator, method=method, cv="prefit")


def build_logistic_regression(seed: int) -> Pipeline:
    preprocessor = build_preprocessor(scale=True)
    # No class_weight: prevalence is handled at the threshold so the output
    # remains interpretable as a probability.
    classifier = LogisticRegression(max_iter=2_000, C=1.0, random_state=seed, n_jobs=None)
    return Pipeline(list(preprocessor.steps) + [("clf", classifier)])


def build_lightgbm(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    seed: int,
) -> Pipeline:
    """Fit LightGBM with monotone constraints and early stopping.

    The preprocessor is fitted first so the constraint vector can be aligned to
    the encoder's output column order, and so LightGBM can see a real validation
    set for early stopping.
    """
    preprocessor = build_preprocessor(scale=False)
    fitted_fit = preprocessor.fit_transform(X_fit)
    fitted_validation = preprocessor.transform(X_validation)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    policy.assert_no_prohibited_features(feature_names)
    constraints = monotone_constraint_vector(feature_names)

    classifier = LGBMClassifier(
        n_estimators=1_500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=200,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        monotone_constraints=constraints,
        monotone_constraints_method="advanced",
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )
    fit_kwargs: dict[str, Any] = {
        "eval_metric": "auc",
        "callbacks": [early_stopping(75, verbose=False), log_evaluation(0)],
    }
    # LightGBM 4.7 renamed `eval_set` to `eval_X`/`eval_y`; support both so the
    # pipeline is not pinned to one side of that change.
    if "eval_X" in signature(classifier.fit).parameters:
        fit_kwargs |= {"eval_X": fitted_validation, "eval_y": y_validation}
    else:
        fit_kwargs["eval_set"] = [(fitted_validation, y_validation)]
    classifier.fit(fitted_fit, y_fit, **fit_kwargs)
    LOGGER.info("LightGBM stopped at %s trees", classifier.best_iteration_)
    return Pipeline(list(preprocessor.steps) + [("clf", classifier)])


def select_calibrator(
    base_pipeline: Pipeline,
    X_calibration: pd.DataFrame,
    y_calibration: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
) -> tuple[Any, str, dict[str, float]]:
    """Choose isotonic or Platt scaling by Brier score on held-out data."""
    scores: dict[str, float] = {}
    for method in CALIBRATION_METHODS:
        candidate = _calibrator(base_pipeline, method).fit(X_calibration, y_calibration)
        probability = candidate.predict_proba(X_validation)[:, 1]
        scores[method] = float(brier_score_loss(y_validation, probability))

    best_method = min(scores, key=scores.get)
    # Refit the winner on the full calibration pool now that the choice is made.
    full = pd.concat([X_calibration, X_validation], ignore_index=True)
    full_y = np.concatenate([y_calibration, y_validation])
    final = _calibrator(base_pipeline, best_method).fit(full, full_y)
    return final, best_method, scores


def train_one(
    name: str,
    base_pipeline: Pipeline,
    splits: data.Splits,
    X_calibration: pd.DataFrame,
    y_calibration: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    version: str,
    args: argparse.Namespace,
) -> tuple[bundle_module.ModelBundle, dict[str, Any]]:
    LOGGER.info("[%s] calibrating", name)
    calibrated, method, calibration_scores = select_calibrator(
        base_pipeline, X_calibration, y_calibration, X_validation, y_validation
    )

    LOGGER.info("[%s] selecting decision threshold", name)
    validation_probability = calibrated.predict_proba(X_validation)[:, 1]
    decision_policy, sweep = thresholds.build_policy(
        y_validation,
        validation_probability,
        false_positive_cost=args.fp_cost,
        false_negative_cost=args.fn_cost,
    )
    operating_points = thresholds.constrained_operating_points(sweep)

    LOGGER.info("[%s] evaluating on the held-out test cohort", name)
    test_probability = calibrated.predict_proba(splits.X_test)[:, 1]
    uncalibrated_probability = base_pipeline.predict_proba(splits.X_test)[:, 1]

    test_evaluation = metrics.evaluate(
        splits.y_test, test_probability, threshold=decision_policy.threshold
    )
    uncalibrated_evaluation = metrics.evaluate(
        splits.y_test, uncalibrated_probability, threshold=0.5
    )
    LOGGER.info("[%s] test: %s", name, test_evaluation.summary_line())

    fairness = segment_report(
        splits.y_test,
        test_probability,
        decision_policy.threshold,
        splits.monitoring_test,
    )
    if fairness["flagged"]:
        LOGGER.warning("[%s] fairness screen flagged segments: %s", name, fairness["flagged"])

    attributor = Attributor(base_pipeline)
    sample = splits.X_test.head(min(IMPORTANCE_SAMPLE, len(splits.X_test)))
    global_importance = attributor.global_importance(sample)

    feature_names = [str(n) for n in base_pipeline[:-1].get_feature_names_out()]
    policy.assert_no_prohibited_features(feature_names)

    model_metrics = {
        "test": test_evaluation.to_dict(),
        "test_uncalibrated_at_0.5": uncalibrated_evaluation.to_dict(),
        "calibration_selection": calibration_scores,
        "operating_points": operating_points,
        "global_importance": global_importance,
    }

    model_bundle = bundle_module.ModelBundle(
        name=name,
        display_name=DISPLAY_NAMES.get(name, name),
        version=version,
        base_pipeline=base_pipeline,
        calibrated_model=calibrated,
        policy=decision_policy,
        feature_names=feature_names,
        calibration_method=method,
        metrics=model_metrics,
        provenance={
            "trained_at": version,
            "libraries": bundle_module.library_versions(),
            "seed": args.seed,
            "split_sizes": splits.sizes(),
            "split_warnings": splits.warnings,
        },
        reference=bundle_module.reference_distribution(splits.X_fit),
    )

    manifest_entry = {
        "display_name": model_bundle.display_name,
        "calibration_method": method,
        "calibration_brier_by_method": calibration_scores,
        "decision_policy": decision_policy.to_dict(),
        "metrics": {
            "test": test_evaluation.to_dict(),
            "test_uncalibrated_at_0.5": uncalibrated_evaluation.to_dict(),
        },
        "operating_points": operating_points,
        "fairness": fairness,
        "global_importance": global_importance,
        "n_features": len(feature_names),
    }
    return model_bundle, manifest_entry


def render_model_card(manifest: dict[str, Any], destination: Path) -> Path:
    """Write a model card from the manifest, so documentation cannot drift."""
    lines: list[str] = [
        "# Model Card - Can I borrow.ai loan default risk",
        "",
        f"**Version:** `{manifest['version']}`  ",
        f"**Trained:** {manifest['version']}  ",
        f"**Dataset:** `{manifest['dataset']['path']}` "
        f"({manifest['dataset']['rows']:,} rows, "
        f"{manifest['dataset']['default_rate']:.2%} default rate)  ",
        f"**Data SHA-256:** `{manifest['dataset']['sha256']}`",
        "",
        "## Intended use",
        "",
        "Decision support for consumer loan underwriting: it ranks and prices default",
        "risk. It is not an automated approval system and must not be the sole basis",
        "for an adverse action.",
        "",
        "## Known limitations",
        "",
    ]
    for warning in manifest.get("split_warnings", []):
        lines.append(f"- {warning}")
    false_negative_cost = manifest["costs"]["false_negative"]
    false_positive_cost = manifest["costs"]["false_positive"]
    lines += [
        "- Cost ratios used to select the decision threshold are placeholders "
        f"(FN:FP = {false_negative_cost:g}:{false_positive_cost:g}). "
        "Replace with validated net-loss estimates before production use.",
        "- Trained on a single static extract; no vintage or macroeconomic controls.",
        "- The default dataset is SYNTHETIC Nigerian data generated by "
        "`canborrow.synthetic_ng`. The model learns the stated assumptions of that "
        "generator, not real Nigerian repayment behaviour. Retrain on a real loan "
        "book before any lending decision.",
        "",
        "## Fair lending",
        "",
        "Excluded from the model matrix: "
        f"{', '.join(policy.EXCLUDED_FROM_MODEL)} "
        "(excluded under Nigerian fair-treatment rules: CBN consumer protection, "
        "FCCPA 2018, Constitution s.42).",
        "",
    ]
    for feature, justification in policy.RETAINED_WITH_JUSTIFICATION.items():
        lines.append(f"- **{feature}** - {justification}")
    lines += ["", "## Performance (held-out test cohort)", ""]
    lines.append("| Model | AP | ROC-AUC | KS | Brier | ECE | Threshold | Precision | Recall |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for entry in manifest["models"].values():
        test = entry["metrics"]["test"]
        lines.append(
            f"| {entry['display_name']} "
            f"| {test['ranking']['average_precision']:.4f} "
            f"| {test['ranking']['roc_auc']:.4f} "
            f"| {test['ranking']['ks']:.4f} "
            f"| {test['calibration']['brier']:.4f} "
            f"| {test['calibration']['expected_calibration_error']:.4f} "
            f"| {test['threshold']:.3f} "
            f"| {test['decision']['precision']:.3f} "
            f"| {test['decision']['recall']:.3f} |"
        )
    lines += ["", "## Fair-lending screen", ""]
    for entry in manifest["models"].values():
        status = entry["fairness"]["status"]
        flagged = entry["fairness"]["flagged"] or "none"
        lines.append(f"- **{entry['display_name']}**: {status}; flagged segments: {flagged}")
    lines += [
        "",
        "## Reproduction",
        "",
        "```bash",
        "python -m canborrow.training.train --promote",
        "```",
        "",
        "Library versions are recorded in `manifest.json` beside the artifacts.",
        "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and version loan default models.")
    parser.add_argument("--data", type=Path, default=None, help="Path to the training CSV.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic_regression", "lightgbm"],
        choices=["logistic_regression", "lightgbm"],
    )
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--fp-cost", type=float, default=config.FALSE_POSITIVE_COST)
    parser.add_argument("--fn-cost", type=float, default=config.FALSE_NEGATIVE_COST)
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Train on a random subsample of N rows (for a fast smoke run).",
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Point `latest` at this version. Off by default: training a model "
        "and serving it are separate decisions.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s"
    )
    args = parse_args(argv)

    source = args.data or config.DATA_PATH
    LOGGER.info("Loading %s", source)
    frame = data.load_dataset(source)
    if args.sample:
        frame = frame.sample(n=min(args.sample, len(frame)), random_state=args.seed)
        LOGGER.warning("Training on a %s-row subsample; not a production run", len(frame))

    splits = data.make_splits(frame, seed=args.seed)
    LOGGER.info("Split sizes: %s", splits.sizes())

    # The calibration pool is halved: one half fits the calibrator, the other
    # selects the method and tunes the threshold. Neither has been seen by the
    # classifier.
    calibration_index, validation_index = train_test_split(
        np.arange(len(splits.X_calibration)),
        test_size=0.5,
        stratify=splits.y_calibration,
        random_state=args.seed,
    )
    X_calibration = splits.X_calibration.iloc[calibration_index].reset_index(drop=True)
    y_calibration = splits.y_calibration[calibration_index]
    X_validation = splits.X_calibration.iloc[validation_index].reset_index(drop=True)
    y_validation = splits.y_calibration[validation_index]

    version = bundle_module.new_version()
    LOGGER.info("Artifact version %s", version)

    manifest: dict[str, Any] = {
        "version": version,
        "purpose": "Full retrain with calibration, monotone constraints and a cost-based threshold",
        "libraries": bundle_module.library_versions(),
        "seed": args.seed,
        "costs": {"false_positive": args.fp_cost, "false_negative": args.fn_cost},
        "dataset": {
            "path": str(source),
            "sha256": bundle_module.sha256_file(Path(source)),
            "rows": int(len(frame)),
            "default_rate": float(frame[config.TARGET_COLUMN].mean()),
        },
        "split_sizes": splits.sizes(),
        "split_warnings": splits.warnings,
        "excluded_features": list(policy.EXCLUDED_FROM_MODEL),
        "models": {},
    }

    for name in args.models:
        LOGGER.info("[%s] fitting", name)
        if name == "logistic_regression":
            base = build_logistic_regression(args.seed)
            base.fit(splits.X_fit, splits.y_fit)
        else:
            base = build_lightgbm(
                splits.X_fit, splits.y_fit, X_validation, y_validation, args.seed
            )

        model_bundle, entry = train_one(
            name,
            base,
            splits,
            X_calibration,
            y_calibration,
            X_validation,
            y_validation,
            version,
            args,
        )
        path = bundle_module.save_bundle(model_bundle)
        entry["artifact"] = str(path)
        entry["artifact_sha256"] = bundle_module.sha256_file(path)
        manifest["models"][name] = entry
        LOGGER.info("[%s] saved %s", name, path)

    manifest_path = bundle_module.write_manifest(version, manifest)
    LOGGER.info("Manifest written to %s", manifest_path)

    # The card belongs with the version it describes. The copy at the project
    # root tracks whatever is currently promoted, so it is only refreshed when
    # this version actually becomes the serving model - otherwise an
    # experimental or test run would overwrite the card for the live model.
    card = render_model_card(manifest, config.artifact_dir(version) / "MODEL_CARD.md")
    LOGGER.info("Model card written to %s", card)

    if args.promote:
        pointer = bundle_module.promote(version)
        render_model_card(manifest, config.MODEL_CARD_PATH)
        LOGGER.info("Promoted %s to latest (%s)", version, pointer)
    else:
        LOGGER.info(
            "Not promoted. Review %s, then run: "
            "python -c \"from canborrow.bundle import promote; promote('%s')\"",
            manifest_path,
            version,
        )

    print(json.dumps({"version": version, "models": list(manifest["models"])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
