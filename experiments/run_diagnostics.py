"""Evaluate imbalance and category errors using the frozen selected classifier."""

import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd

from sentinel_ml.data import CHECKSUM, SEED, split, validate_processed
from sentinel_ml.diagnostics import diagnose
from sentinel_ml.evaluation import compare_models
from sentinel_ml.features import PREDICTORS
from sentinel_ml.inference import MAX_ROWS, ROOT, load_model, predict


def main():
    """Validate inputs and write deterministic diagnostics without modifying baseline artifacts."""
    source = ROOT / "data/raw/rt-iot2022.zip"
    path = ROOT / "data/processed/cleaned_dataset.parquet"
    saved = json.loads((ROOT / "artifacts/results/experiment.json").read_text())
    provenance = json.loads(
        (ROOT / "data/processed/transformation_log.json").read_text()
    )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    processed_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    selected = saved["selection"]["selected_model"]
    if (
        source_hash != CHECKSUM
        or source_hash != saved["source_sha256"]
        or source_hash != provenance["source_sha256"]
        or processed_hash != saved["processed_sha256"]
        or processed_hash
        != provenance["transformations"][6]["execution"]["parquet_sha256"]
        or saved["seed"] != SEED
        or selected != "hist_gradient_boosting"
        or compare_models(saved["models"]) != selected
        or saved["selection"]["metric"] != "validation average precision"
    ):
        raise ValueError(
            "Dataset provenance or selected model does not match the saved experiment."
        )
    frame = pd.read_parquet(path)
    validate_processed(frame)
    partitions = split(frame)
    if {name: len(indices) for name, indices in partitions.items()} != saved[
        "partitions"
    ]:
        raise ValueError("Partition sizes do not match the saved experiment.")
    model, threshold = load_model(selected)
    test = frame.iloc[partitions["test"]]
    inputs = test.loc[:, list(PREDICTORS)]
    # Inference applies a strict batch limit; preserve the order across batches.
    scores = np.concatenate(
        [
            predict(inputs.iloc[i : i + MAX_ROWS], selected, model, threshold)[
                "malicious_score"
            ].to_numpy()
            for i in range(0, len(inputs), MAX_ROWS)
        ]
    )
    report = diagnose(test.Attack_type, test.binary_target, scores, threshold)
    if (
        report["selected_model"]["confusion_matrix"]
        != saved["test_selected_model"]["confusion_matrix"]
    ):
        raise ValueError("Held-out confusion matrix differs from the saved experiment.")
    matrix = report["selected_model"]["confusion_matrix"]
    if (
        sum(row["false_positives"] for row in report["benign_categories"])
        != matrix[0][1]
        or sum(row["false_negatives"] for row in report["attack_categories"])
        != matrix[1][0]
    ):
        raise ValueError("Category errors do not reconcile with the confusion matrix.")
    report = {
        "source_sha256": source_hash,
        "processed_sha256": processed_hash,
        "seed": SEED,
        "selected_model_name": selected,
        "model_sha256": saved["artifacts"][selected]["sha256"],
        "partition": "test",
        "test_observations": len(test),
        **report,
    }
    target = ROOT / "artifacts/results/imbalance_diagnostics.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=target.parent, delete=False
        ) as file:
            temporary = file.name
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
