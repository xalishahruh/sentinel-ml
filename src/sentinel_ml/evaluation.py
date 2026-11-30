"""Shared binary classification metrics and validation-based threshold selection."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(y_true, probabilities, threshold=0.5):
    """Return binary classification metrics for probabilities and a fixed threshold."""
    y = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "average_precision": float(average_precision_score(y, probabilities)),
        "support": {"benign": int(tn + fp), "malicious": int(tp + fn)},
    }


def select_threshold(y_true, probabilities):
    """Choose the validation threshold maximizing F1; ties favor the lowest threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )
    return float(thresholds[np.argmax(f1)])


def compare_models(results):
    """Choose maximum validation average precision, breaking ties by model name."""
    return min(
        results,
        key=lambda name: (-results[name]["validation"]["average_precision"], name),
    )
