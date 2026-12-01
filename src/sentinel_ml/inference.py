"""Validated inference with the saved, validation-selected pipelines."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from sentinel_ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, PREDICTORS

ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ("logistic", "random_forest", "hist_gradient_boosting")
MAX_ROWS = 10000


def load_model(name):
    """Load a named saved pipeline and its validation threshold after integrity checks."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown classifier: {name}")
    try:
        metadata = json.loads((ROOT / "artifacts/results/experiment.json").read_text())
        record = metadata["models"][name]
        artifact = metadata["artifacts"][name]
        path = ROOT / "artifacts/models" / f"{name}.joblib"
        if artifact["path"] != f"artifacts/models/{name}.joblib":
            raise ValueError(f"Unexpected model path for {name}.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact["sha256"]:
            raise ValueError(f"Model checksum mismatch for {name}.")
        threshold = float(record["validation"]["threshold"])
        candidate = record["candidates"][record["selected_candidate"]]
        if candidate["validation"]["threshold"] != threshold:
            raise ValueError(f"Inconsistent saved threshold for {name}.")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError(f"Invalid saved threshold for {name}.")
        return joblib.load(path), threshold
    except (OSError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot load saved classifier {name}: {exc}") from exc


def validate_input(frame):
    """Validate and order a batch of raw predictors without modifying its values."""
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")
    if not 1 <= len(frame) <= MAX_ROWS:
        raise ValueError(f"Input must contain between 1 and {MAX_ROWS:,} rows.")
    if frame.columns.has_duplicates:
        raise ValueError("Duplicate input columns are not allowed.")
    missing = sorted(set(PREDICTORS) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(PREDICTORS), key=str)
    if missing or unexpected:
        raise ValueError(
            f"Invalid columns. Missing: {missing}; unexpected: {unexpected}."
        )
    for name in NUMERIC_FEATURES:
        col = frame[name]
        if not is_numeric_dtype(col) or is_bool_dtype(col):
            raise ValueError(f"Invalid numeric type in {name}.")
        if col.isna().any() or not np.isfinite(col.to_numpy()).all():
            raise ValueError(f"Missing or non-finite numeric value in {name}.")
    for name in ("id.orig_p", "id.resp_p"):
        if not frame[name].between(0, 65535).all() or (frame[name] % 1 != 0).any():
            raise ValueError(f"Port {name} must be a whole number from 0 to 65535.")
    for name in CATEGORICAL_FEATURES:
        if (
            not frame[name]
            .map(
                lambda v: (
                    isinstance(v, str)
                    and bool(v.strip())
                    and v == v.strip()
                    and len(v) <= 128
                    and v.isprintable()
                )
            )
            .all()
        ):
            raise ValueError(
                f"Invalid categorical value in {name}; use a non-empty text value."
            )
    return frame.loc[:, list(PREDICTORS)]


def predict(frame, name, model, threshold):
    """Return scores and thresholded labels in the same row order as the input."""
    inputs = validate_input(frame)
    if name not in MODEL_NAMES or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid classifier or decision threshold.")
    scores = model.predict_proba(inputs)[:, 1]
    predicted = (scores >= threshold).astype(int)
    return pd.DataFrame(
        {
            "row_id": frame.index,
            "model": name,
            "malicious_score": scores,
            "threshold": threshold,
            "predicted_class": predicted,
            "label": np.where(predicted == 1, "Malicious", "Benign"),
        }
    )
