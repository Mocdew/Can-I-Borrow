"""Dataset loading and splitting."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .features import MODEL_INPUT_COLUMNS
from .policy import MONITORED_ATTRIBUTES

LOGGER = logging.getLogger(__name__)

#: Columns that, if present, would allow a chronological split. None exist in
#: the supplied dataset - see `Splits.warnings`.
DATE_COLUMN_CANDIDATES = ("OriginationDate", "ApplicationDate", "Date", "Vintage", "Month")


@dataclass
class Splits:
    """Three-way split: fit, calibrate, test.

    The calibration slice is withheld from model fitting so the calibrator is
    fitted on scores the classifier has never seen. Calibrating on training
    predictions produces a calibrator that looks excellent and generalizes
    poorly.
    """

    X_fit: pd.DataFrame
    y_fit: np.ndarray
    X_calibration: pd.DataFrame
    y_calibration: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    monitoring_test: pd.DataFrame
    warnings: list[str]

    def sizes(self) -> dict[str, int]:
        return {
            "fit": len(self.X_fit),
            "calibration": len(self.X_calibration),
            "test": len(self.X_test),
        }


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    source = Path(path) if path is not None else config.DATA_PATH
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found at {source}. Generate the synthetic Nigerian dataset with "
            "`python -m canborrow.synthetic_ng`, or set CANBORROW_DATA to your own loan book."
        )
    frame = pd.read_csv(source)
    required = set(MODEL_INPUT_COLUMNS) | {config.TARGET_COLUMN}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset {source} is missing required columns: {missing}")
    return frame


def make_splits(
    frame: pd.DataFrame,
    test_fraction: float = config.TEST_FRACTION,
    calibration_fraction: float = config.CALIBRATION_FRACTION,
    seed: int = config.RANDOM_SEED,
) -> Splits:
    """Stratified three-way split, with an explicit caveat about time.

    A random split assumes applications are exchangeable. Credit performance is
    driven by the macroeconomic cycle, so a random split systematically
    overstates how a model will perform on next quarter's applications. This
    dataset carries no date column, so an out-of-time split is impossible and
    every metric produced from it is optimistic by an amount that cannot be
    measured from the data alone.
    """
    warnings: list[str] = []
    if not any(column in frame.columns for column in DATE_COLUMN_CANDIDATES):
        message = (
            "No date column found; using a stratified random split. Out-of-time "
            "validation is not possible with this dataset, so reported metrics are "
            "optimistic by an unquantifiable margin. Capture an origination date "
            "before relying on these numbers."
        )
        warnings.append(message)
        LOGGER.warning(message)

    y = frame[config.TARGET_COLUMN].astype(int).to_numpy()
    X = frame.loc[:, list(MODEL_INPUT_COLUMNS)]
    monitoring_columns = [
        column for column in MONITORED_ATTRIBUTES if column in frame.columns
    ]
    monitoring = frame.loc[:, monitoring_columns]

    indices = np.arange(len(frame))
    train_index, test_index = train_test_split(
        indices, test_size=test_fraction, stratify=y, random_state=seed
    )
    fit_index, calibration_index = train_test_split(
        train_index,
        test_size=calibration_fraction,
        stratify=y[train_index],
        random_state=seed,
    )

    return Splits(
        X_fit=X.iloc[fit_index].reset_index(drop=True),
        y_fit=y[fit_index],
        X_calibration=X.iloc[calibration_index].reset_index(drop=True),
        y_calibration=y[calibration_index],
        X_test=X.iloc[test_index].reset_index(drop=True),
        y_test=y[test_index],
        monitoring_test=monitoring.iloc[test_index].reset_index(drop=True),
        warnings=warnings,
    )


def sample_records(frame: pd.DataFrame, per_class: int = 10, seed: int = config.RANDOM_SEED):
    """A balanced handful of real rows for the UI sample loader."""
    non_default = frame[frame[config.TARGET_COLUMN] == 0].head(per_class)
    default = frame[frame[config.TARGET_COLUMN] == 1].head(per_class)
    combined = pd.concat([non_default, default]).sample(frac=1.0, random_state=seed)
    return combined.to_dict(orient="records")
