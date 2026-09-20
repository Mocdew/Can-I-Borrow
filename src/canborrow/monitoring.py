"""Production monitoring: score logging and population drift.

A credit model degrades with the economic cycle, and the previous system had no
way to notice. Every scored request is now appended to a JSONL log tagged with
the model version, and the feature distribution of recent traffic can be
compared against the training reference stored in the bundle.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import config

LOGGER = logging.getLogger(__name__)

_LOG_LOCK = threading.Lock()


def population_stability_index(
    reference_proportions: Iterable[float],
    observed_proportions: Iterable[float],
    epsilon: float = 1e-6,
) -> float:
    """PSI between two discrete distributions.

    Convention: below 0.10 is stable, 0.10-0.25 warrants investigation, above
    0.25 indicates a material shift.
    """
    reference = np.clip(np.asarray(list(reference_proportions), dtype=float), epsilon, None)
    observed = np.clip(np.asarray(list(observed_proportions), dtype=float), epsilon, None)
    reference = reference / reference.sum()
    observed = observed / observed.sum()
    return float(np.sum((observed - reference) * np.log(observed / reference)))


def drift_report(reference: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """PSI per feature against the training-time reference distribution."""
    if not reference or frame.empty:
        return {"status": "unavailable", "features": {}}

    features: dict[str, Any] = {}

    for column, spec in reference.get("numeric", {}).items():
        if column not in frame.columns:
            continue
        edges = np.asarray(spec["edges"], dtype=float)
        values = pd.to_numeric(frame[column], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0 or edges.size < 2:
            continue
        counts, _ = np.histogram(np.clip(values, edges[0], edges[-1]), bins=edges)
        psi = population_stability_index(spec["proportions"], counts / max(counts.sum(), 1))
        features[column] = {"psi": round(psi, 4), "status": _psi_status(psi)}

    for column, spec in reference.get("categorical", {}).items():
        if column not in frame.columns:
            continue
        categories = list(spec.keys())
        observed_counts = frame[column].astype(str).value_counts()
        observed = [float(observed_counts.get(category, 0)) for category in categories]
        if sum(observed) == 0:
            continue
        psi = population_stability_index([spec[c] for c in categories], observed)
        features[column] = {"psi": round(psi, 4), "status": _psi_status(psi)}

    worst = max((entry["psi"] for entry in features.values()), default=0.0)
    return {
        "status": _psi_status(worst),
        "rows_compared": int(len(frame)),
        "reference_rows": int(reference.get("rows", 0)),
        "worst_psi": round(float(worst), 4),
        "features": dict(sorted(features.items(), key=lambda item: -item[1]["psi"])),
    }


def _psi_status(psi: float) -> str:
    if psi >= config.PSI_ALERT:
        return "alert"
    if psi >= config.PSI_WARN:
        return "warning"
    return "stable"


def log_scores(
    entries: list[dict[str, Any]],
    path: Path | None = None,
) -> None:
    """Append scored requests for later drift and outcome analysis.

    Best effort: a logging failure must never fail a prediction, but it is
    surfaced in the application log rather than swallowed.
    """
    if not entries:
        return
    destination = Path(path) if path is not None else config.SCORE_LOG_PATH
    timestamp = datetime.now(UTC).isoformat()
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK, destination.open("a", encoding="utf-8") as stream:
            for entry in entries:
                stream.write(json.dumps({"logged_at": timestamp, **entry}, default=str) + "\n")
    except OSError as exc:
        LOGGER.warning("Score logging failed (%s); predictions were unaffected", exc)


def read_recent_scores(limit: int = 5000, path: Path | None = None) -> pd.DataFrame:
    """Load the tail of the score log for drift analysis."""
    source = Path(path) if path is not None else config.SCORE_LOG_PATH
    if not source.exists():
        return pd.DataFrame()
    with source.open("r", encoding="utf-8") as stream:
        lines = stream.readlines()[-limit:]
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not records:
        return pd.DataFrame()
    frame = pd.DataFrame.from_records(records)
    if "features" in frame.columns:
        expanded = pd.json_normalize(frame["features"])
        frame = pd.concat([frame.drop(columns=["features"]), expanded], axis=1)
    return frame
