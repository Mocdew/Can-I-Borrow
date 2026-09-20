"""Model artifacts, versioning and the manifest.

Previously the repository contained two `.pkl` files, no training script for one
of them (the other lived in a git-ignored `scratch/` directory), and no record
of the data, the split, the metrics or the library versions that produced
either. Nothing in the repository was reproducible.

A bundle here is one self-contained, versioned object: preprocessing,
estimator, calibrator, decision policy, evaluation results and provenance. The
serving layer loads a bundle by version; it never assembles one.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import __version__, config
from .thresholds import ThresholdPolicy

BUNDLE_FORMAT = 2


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    import lightgbm
    import sklearn

    return {
        "python": platform.python_version(),
        "canborrow": __version__,
        "scikit_learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "joblib": joblib.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def reference_distribution(frame: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    """Training-set distribution summary, used later to compute drift (PSI).

    Numeric columns are stored as quantile edges plus the proportion falling in
    each bin; categoricals as category frequencies.
    """
    reference: dict[str, Any] = {"rows": int(len(frame)), "numeric": {}, "categorical": {}}
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            values = series.to_numpy(dtype=float)
            edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
            if edges.size < 2:
                continue
            counts, _ = np.histogram(values, bins=edges)
            proportions = counts / max(counts.sum(), 1)
            reference["numeric"][column] = {
                "edges": [float(edge) for edge in edges],
                "proportions": [float(value) for value in proportions],
            }
        else:
            counts = series.astype(str).value_counts(normalize=True)
            reference["categorical"][column] = {
                str(key): float(value) for key, value in counts.items()
            }
    return reference


@dataclass
class ModelBundle:
    """Everything required to score, explain and audit one model version."""

    name: str
    display_name: str
    version: str
    base_pipeline: Any
    calibrated_model: Any
    policy: ThresholdPolicy
    feature_names: list[str]
    calibration_method: str
    metrics: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    reference: dict[str, Any] = field(default_factory=dict)
    bundle_format: int = BUNDLE_FORMAT

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default."""
        return np.asarray(self.calibrated_model.predict_proba(frame))[:, 1]

    def summary(self) -> dict[str, Any]:
        return {
            "key": self.name,
            "name": self.display_name,
            "version": self.version,
            "calibration_method": self.calibration_method,
            "threshold": self.policy.threshold,
            "tier_edges": list(self.policy.tier_edges),
            "prevalence": self.policy.prevalence,
            "features_count": len(self.feature_names),
            "trained_at": self.provenance.get("trained_at"),
            "libraries": self.provenance.get("libraries", {}),
        }


def bundle_path(version: str, name: str) -> Path:
    return config.artifact_dir(version) / f"{name}.joblib"


def save_bundle(bundle: ModelBundle) -> Path:
    """Write a bundle atomically so a crash cannot leave a partial artifact."""
    directory = config.artifact_dir(bundle.version)
    directory.mkdir(parents=True, exist_ok=True)
    destination = bundle_path(bundle.version, bundle.name)
    temporary = destination.with_suffix(".joblib.tmp")
    joblib.dump(bundle, temporary, compress=3)
    temporary.replace(destination)
    return destination


def load_bundle(name: str, version: str = "latest") -> ModelBundle:
    resolved = resolve_version(version)
    path = bundle_path(resolved, name)
    if not path.exists():
        available = ", ".join(available_models(resolved)) or "none"
        raise FileNotFoundError(
            f"No bundle {name!r} at version {resolved!r}. Available: {available}. "
            "Run `python -m canborrow.training.train` to build one."
        )
    bundle = joblib.load(path)
    if getattr(bundle, "bundle_format", 0) != BUNDLE_FORMAT:
        raise ValueError(
            f"Bundle {path} has format {getattr(bundle, 'bundle_format', 'unknown')}, "
            f"expected {BUNDLE_FORMAT}. Retrain against the current code."
        )
    return bundle


def resolve_version(version: str = "latest") -> str:
    if version != "latest":
        return version
    pointer = config.latest_pointer()
    if not pointer.exists():
        raise FileNotFoundError(
            f"No trained models found ({pointer} is missing). "
            "Run `python -m canborrow.training.train` first."
        )
    return str(json.loads(pointer.read_text(encoding="utf-8"))["version"])


def available_models(version: str = "latest") -> list[str]:
    try:
        resolved = resolve_version(version)
    except FileNotFoundError:
        return []
    directory = config.artifact_dir(resolved)
    if not directory.exists():
        return []
    return sorted(path.stem for path in directory.glob("*.joblib"))


def new_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def write_manifest(version: str, manifest: dict[str, Any]) -> Path:
    directory = config.artifact_dir(version)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path


def read_manifest(version: str = "latest") -> dict[str, Any]:
    path = config.artifact_dir(resolve_version(version)) / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def promote(version: str) -> Path:
    """Point `latest` at a version.

    Deliberately a separate step from training: a freshly trained model is not
    automatically the serving model.
    """
    pointer = config.latest_pointer()
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {"version": version, "promoted_at": datetime.now(UTC).isoformat()},
            indent=2,
        ),
        encoding="utf-8",
    )
    return pointer
