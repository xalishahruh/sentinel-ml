"""Post-hoc diagnostics for binary intrusion detection."""

from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

from sentinel_ml.evaluation import evaluate


def baseline_metrics(y_true):
    """Evaluate a constant always-malicious prediction as an imbalance reference."""
    y = np.asarray(y_true)
    metrics = evaluate(y, np.ones(len(y)))
    metrics.update(classification_metrics(y, np.ones(len(y), dtype=int)))
    return metrics


def classification_metrics(y_true, predicted):
    """Return balanced accuracy and MCC for binary predictions."""
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
    }


def category_errors(categories, y_true, predicted, small_support=20):
    """Summarize binary errors by original category; flag support below 20 by default."""
    labels, y, pred = np.asarray(categories), np.asarray(y_true), np.asarray(predicted)
    if not (len(labels) == len(y) == len(pred)) or not len(y):
        raise ValueError(
            "Categories, targets and predictions must have equal nonzero lengths."
        )
    if not np.isin(y, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
        raise ValueError("Targets and predictions must be binary.")
    if pd.isna(labels).any() or small_support < 1:
        raise ValueError(
            "Categories must be present and the support cutoff must be positive."
        )
    data = pd.DataFrame({"category": labels, "target": y, "prediction": pred})
    if data.groupby("category")["target"].nunique().max() != 1:
        raise ValueError("Each original category must map to one binary class.")
    result = {"attack_categories": [], "benign_categories": []}
    for name, group in data.groupby("category", sort=True):
        support = len(group)
        errors = int((group.target != group.prediction).sum())
        record = {
            "category": str(name),
            "support": support,
            "small_support": support < small_support,
        }
        if group.target.iloc[0] == 1:
            record.update(
                detected=support - errors,
                false_negatives=errors,
                recall=(support - errors) / support,
            )
            result["attack_categories"].append(record)
        else:
            record.update(
                correct_benign=support - errors,
                false_positives=errors,
                false_positive_rate=errors / support,
            )
            result["benign_categories"].append(record)
    return result


def wilson_interval(successes, total, confidence=0.95):
    """Return a two-sided Wilson binomial interval; zero observations are undefined."""
    if (
        not isinstance(successes, (int, np.integer))
        or not isinstance(total, (int, np.integer))
        or total <= 0
        or not 0 <= successes <= total
        or not 0 < confidence < 1
    ):
        raise ValueError(
            "Require integer counts 0 <= successes <= total, total > 0, and 0 < confidence < 1."
        )
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [float(max(0, center - margin)), float(min(1, center + margin))]


def hypothetical_precision(recall, false_positive_rate, prevalence):
    """Compute precision at a hypothetical prevalence, assuming fixed recall and FPR."""
    if not all(
        np.isfinite(x) and 0 <= x <= 1
        for x in (recall, false_positive_rate, prevalence)
    ):
        raise ValueError(
            "Recall, false-positive rate and prevalence must be between 0 and 1."
        )
    true_positives = recall * prevalence
    predicted_positive = true_positives + false_positive_rate * (1 - prevalence)
    return float(true_positives / predicted_positive) if predicted_positive else None


def diagnose(categories, y_true, probabilities, threshold):
    """Return post-hoc metrics for fixed scores, labels and a fixed threshold."""
    y = np.asarray(y_true)
    scores = np.asarray(probabilities)
    if len(y) != len(scores) or not np.isin(y, [0, 1]).all() or set(y) != {0, 1}:
        raise ValueError(
            "Expected equally sized scores and binary targets containing both classes."
        )
    if (
        not np.isfinite(scores).all()
        or not ((0 <= scores) & (scores <= 1)).all()
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Scores and threshold must be finite and between 0 and 1.")
    predicted = (scores >= threshold).astype(int)
    model = evaluate(y, scores, threshold)
    model.update(classification_metrics(y, predicted))
    tn, fp = model["confusion_matrix"][0]
    fn, tp = model["confusion_matrix"][1]
    return {
        "always_malicious": baseline_metrics(y),
        "selected_model": model,
        **category_errors(categories, y, predicted),
        "small_support_cutoff": 20,
        "interval_assumptions": "Binomial sampling; excludes session correlation, dataset shift and imperfect independence.",
        "scenario_assumptions": "Hypothetical precision assumes unchanged recall and false-positive rate; it is not measured performance on new traffic.",
        "wilson_95": {
            "recall": wilson_interval(tp, tp + fn),
            "false_positive_rate": wilson_interval(fp, fp + tn),
        },
        "prevalence_scenarios": [
            {
                "prevalence": p,
                "hypothetical_precision": hypothetical_precision(
                    model["recall"], model["false_positive_rate"], p
                ),
            }
            for p in (0.1, 0.01, 0.001)
        ],
    }
