"""Checks for post-hoc imbalance and category diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sentinel_ml.data import split
from sentinel_ml.diagnostics import (
    baseline_metrics,
    category_errors,
    classification_metrics,
    diagnose,
    hypothetical_precision,
    wilson_interval,
)
from sentinel_ml.features import PREDICTORS
from sentinel_ml.inference import MAX_ROWS, load_model, predict


def test_always_malicious_reference():
    metrics = baseline_metrics([0, 0, 1, 1, 1])
    assert metrics["accuracy"] == metrics["average_precision"] == 0.6
    assert metrics["recall"] == 1 and metrics["specificity"] == 0
    assert metrics["false_positive_rate"] == 1 and metrics["balanced_accuracy"] == 0.5
    assert metrics["confusion_matrix"] == [[0, 2], [0, 3]]


def test_balanced_accuracy_and_mcc():
    metrics = classification_metrics([0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0])
    assert metrics["balanced_accuracy"] == pytest.approx(2 / 3)
    assert metrics["mcc"] == pytest.approx(1 / 3)


def test_category_counts_and_small_support():
    result = category_errors(
        ["a", "a", "b", "b", "b"], [1, 1, 0, 0, 0], [1, 0, 0, 1, 0], small_support=3
    )
    attack, benign = result["attack_categories"][0], result["benign_categories"][0]
    assert (
        attack["support"],
        attack["detected"],
        attack["false_negatives"],
        attack["recall"],
        attack["small_support"],
    ) == (2, 1, 1, 0.5, True)
    assert (
        benign["support"],
        benign["correct_benign"],
        benign["false_positives"],
        benign["false_positive_rate"],
        benign["small_support"],
    ) == (3, 2, 1, 1 / 3, False)
    with pytest.raises(ValueError):
        category_errors(["a", "a"], [0, 1], [0, 1])


def test_wilson_interval_boundaries():
    low = wilson_interval(0, 10)
    high = wilson_interval(10, 10)
    assert low[0] == pytest.approx(0) and low[1] == pytest.approx(0.2775328, abs=1e-6)
    assert high[0] == pytest.approx(1 - low[1]) and high[1] == pytest.approx(1)
    for successes, total in ((0, 0), (-1, 10), (11, 10)):
        with pytest.raises(ValueError):
            wilson_interval(successes, total)


def test_prevalence_scenarios_and_validation():
    assert hypothetical_precision(0.9, 0.1, 0.1) == pytest.approx(0.5)
    assert hypothetical_precision(0, 0, 0.1) is None
    for values in ((-1, 0.1, 0.1), (0.9, 1.1, 0.1), (0.9, 0.1, float("nan"))):
        with pytest.raises(ValueError):
            hypothetical_precision(*values)


def test_real_held_out_confusion_matrix_and_categories():
    frame = pd.read_parquet("data/processed/cleaned_dataset.parquet")
    test = frame.iloc[split(frame)["test"]]
    model, threshold = load_model("hist_gradient_boosting")
    X = test.loc[:, list(PREDICTORS)]
    scores = np.concatenate(
        [
            predict(
                X.iloc[i : i + MAX_ROWS], "hist_gradient_boosting", model, threshold
            ).malicious_score.to_numpy()
            for i in range(0, len(X), MAX_ROWS)
        ]
    )
    result = diagnose(test.Attack_type, test.binary_target, scores, threshold)
    expected = json.loads(Path("artifacts/results/experiment.json").read_text())[
        "test_selected_model"
    ]["confusion_matrix"]
    assert result["selected_model"]["confusion_matrix"] == expected
    assert (
        sum(c["false_negatives"] for c in result["attack_categories"]) == expected[1][0]
    )
    assert (
        sum(c["false_positives"] for c in result["benign_categories"]) == expected[0][1]
    )
    assert sum(
        c["support"] for c in result["attack_categories"] + result["benign_categories"]
    ) == len(test)
