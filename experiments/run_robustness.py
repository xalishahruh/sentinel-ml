"""Run controlled feature-policy comparisons on the validation partition."""

import hashlib
import json
import os
import platform
import sys
import tempfile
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
from sentinel_ml.evaluation import compare_models
from sentinel_ml.robustness import compare_sensitivities


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    """Verify the saved baseline, run both variants and atomically save results."""
    start = time.perf_counter()
    baseline_path = Path("artifacts/results/experiment.json")
    baseline = json.loads(baseline_path.read_text())
    data_path = Path("data/processed/cleaned_dataset.parquet")
    provenance = json.loads(Path("data/processed/transformation_log.json").read_text())
    source_hash = sha256(Path("data/raw/rt-iot2022.zip"))
    processed_hash = sha256(data_path)
    selection = baseline["selection"]
    if (source_hash != CHECKSUM or source_hash != provenance["source_sha256"]
        or source_hash != baseline["source_sha256"]
        or processed_hash != provenance["transformations"][6]["execution"]["parquet_sha256"]
        or processed_hash != baseline["processed_sha256"]
        or baseline["seed"] != SEED or baseline["engineered"]
        or selection["metric"] != "validation average precision"
        or selection["threshold"] != "validation F1, lowest threshold on ties"
        or selection["selected_model"] != "hist_gradient_boosting"
        or compare_models(baseline["models"]) != selection["selected_model"]):
        raise ValueError("Baseline provenance or selection metadata does not match.")
    for artifact in baseline["artifacts"].values():
        if sha256(Path(artifact["path"])) != artifact["sha256"]:
            raise ValueError("Baseline model artifact checksum mismatch.")
    artifact = baseline["artifacts"][selection["selected_model"]]
    model = joblib.load(artifact["path"])
    frame = pd.read_parquet(data_path)
    validate_processed(frame)
    partitions = split(frame)
    if ({name: len(indices) for name, indices in partitions.items()} != baseline["partitions"]
        or baseline["partitions"] != {"train": 70746, "validation": 23582, "test": 23583}):
        raise ValueError("Dataset partitions do not match the saved baseline.")
    output = compare_sensitivities(frame, partitions["train"], partitions["validation"], model,
                                   baseline["models"][selection["selected_model"]])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    results = {
        "source_sha256": source_hash,
        "processed_sha256": processed_hash,
        "seed": SEED,
        "baseline_reference": {
            "selected_model": selection["selected_model"],
            "model_artifact_sha256": artifact["sha256"],
            "experiment_sha256": sha256(baseline_path),
            "validation_threshold": baseline["models"][selection["selected_model"]]["validation"]["threshold"],
        },
        "partitions": {name: len(partitions[name]) for name in ("train", "validation")},
        **output,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
                        "joblib": joblib.__version__, "platform": platform.platform(),
                        "max_rss_raw": rss, "max_rss_unit": ("bytes" if sys.platform == "darwin" else "KiB") if resource else None},
        "elapsed_seconds": time.perf_counter() - start,
    }
    target = Path("artifacts/results/sensitivity.json")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False) as file:
            temporary = file.name
            json.dump(results, file, indent=2, allow_nan=False)
            file.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps({"comparisons": results["comparisons"], "elapsed_seconds": results["elapsed_seconds"],
                      "max_rss_raw": rss, "max_rss_unit": results["environment"]["max_rss_unit"]}, indent=2))


if __name__ == "__main__":
    main()
