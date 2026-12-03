"""Run and persist a bounded, validation-selected classifier comparison."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None

import joblib
import numpy as np
import pandas as pd
import sklearn

from sentinel_ml.data import CHECKSUM, SEED, split, validate_processed
from sentinel_ml.evaluation import compare_models, evaluate
from sentinel_ml.features import PREDICTORS
from sentinel_ml.training import train_models


def main():
    """Run the comparison; use --engineered to add forward-packet share."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engineered", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.engineered:
        parser.error("Use experiments/run_robustness.py for feature engineering experiments.")
    if not args.evaluate_only and (Path("artifacts/results/experiment.json").exists()
                                   or any(Path("artifacts/models").glob("*.joblib"))):
        parser.error("Baseline artifacts already exist; refusing to overwrite them.")
    start = time.perf_counter()
    path = Path("data/processed/cleaned_dataset.parquet")
    provenance = json.loads(Path("data/processed/transformation_log.json").read_text())
    source_hash = hashlib.sha256(
        Path("data/raw/rt-iot2022.zip").read_bytes()
    ).hexdigest()
    processed_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        source_hash != CHECKSUM
        or source_hash != provenance["source_sha256"]
        or processed_hash
        != provenance["transformations"][6]["execution"]["parquet_sha256"]
    ):
        raise ValueError("Dataset checksum does not match transformation provenance.")
    frame = pd.read_parquet(path)
    validate_processed(frame)
    partitions = split(frame)
    result_path = Path("artifacts/results/experiment.json")
    if args.evaluate_only:
        results = json.loads(result_path.read_text())
        records = results["models"]
        selected = results["selection"]["selected_model"]
        if (results["source_sha256"] != source_hash
            or results["processed_sha256"] != processed_hash
            or results["seed"] != SEED
            or results["partitions"] != {name: len(indices) for name, indices in partitions.items()}
            or compare_models(records) != selected
            or set(records) != set(results["artifacts"])):
            raise ValueError("Saved experiment metadata does not match the current data or selection.")
        models = {}
        for name, artifact in results["artifacts"].items():
            file = Path(artifact["path"])
            if hashlib.sha256(file.read_bytes()).hexdigest() != artifact["sha256"]:
                raise ValueError(f"Model artifact checksum mismatch: {name}")
            models[name] = joblib.load(file)
    else:
        models, records = train_models(frame, partitions, engineered=args.engineered)
        selected = compare_models(records)
    thresholds = {name: records[name]["validation"]["threshold"] for name in models}
    threshold = thresholds[selected]
    print(
        f"Selected {selected} by validation average precision; threshold {threshold:.6f}",
        flush=True,
    )

    # The test partition is first accessed after all choices are fixed.
    test = partitions["test"]
    X_test = frame.iloc[test].loc[:, list(PREDICTORS)]
    y_test = frame.binary_target.to_numpy(copy=False)[test]
    test_models = {
        name: evaluate(y_test, model.predict_proba(X_test)[:, 1], thresholds[name])
        for name, model in models.items()
    }
    test_metrics = test_models[selected]
    if args.evaluate_only:
        if test_metrics != results["test_selected_model"]:
            raise ValueError("Selected model metrics differ from the saved experiment.")
        if "test_models" in results and test_models != results["test_models"]:
            raise ValueError("Test model metrics differ from the saved experiment.")
        if "test_models" not in results:
            results["test_models"] = test_models
            result_path.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(test_models, indent=2), flush=True)
        return

    model_dir = Path("artifacts/models")
    result_dir = Path("artifacts/results")
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    verification = frame.iloc[partitions["validation"][:100]].loc[:, list(PREDICTORS)]
    artifacts = {}
    for name, model in models.items():
        file = model_dir / f"{name}.joblib"
        expected = model.predict_proba(verification)
        joblib.dump(model, file, compress=3)
        restored = joblib.load(file)
        actual = restored.predict_proba(verification)
        np.testing.assert_array_equal(
            model.predict(verification), restored.predict(verification)
        )
        np.testing.assert_allclose(expected, actual, rtol=0, atol=0)
        artifacts[name] = {
            "path": file.as_posix(),
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "reload_probabilities_identical": True,
            "reload_predictions_identical": True,
        }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    results = {
        "source_sha256": source_hash,
        "processed_sha256": processed_hash,
        "seed": SEED,
        "engineered": args.engineered,
        "partitions": {name: len(indices) for name, indices in partitions.items()},
        "selection": {
            "metric": "validation average precision",
            "candidate_tie_break": "first candidate",
            "model_tie_break": "alphabetical model name",
            "threshold": "validation F1, lowest threshold on ties",
            "selected_model": selected,
        },
        "models": records,
        "test_selected_model": test_metrics,
        "test_models": test_models,
        "artifacts": artifacts,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "platform": platform.platform(),
            "max_rss_raw": rss,
            "max_rss_unit": ("bytes" if sys.platform == "darwin" else "KiB") if resource else None,
        },
        "elapsed_seconds": time.perf_counter() - start,
    }
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    print(
        json.dumps(
            {
                "test": test_metrics,
                "elapsed_seconds": results["elapsed_seconds"],
                "max_rss": rss,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
