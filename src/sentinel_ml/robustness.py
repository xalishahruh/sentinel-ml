"""Controlled validation comparisons against the saved classifier."""

from time import perf_counter

from sentinel_ml.evaluation import evaluate, select_threshold
from sentinel_ml.features import PORT_COLUMNS, PREDICTORS, effective_features
from sentinel_ml.training import build_pipeline

CONFIGURATIONS = {
    "engineered": {"engineered": True, "feature_policy": "all"},
    "no_ports": {"engineered": False, "feature_policy": "no_ports"},
}


def compare_sensitivities(frame, train_indices, validation_indices, baseline_model, baseline_record):
    """Fit two controlled variants on train rows and compare validation metrics.

    The supplied baseline record must be the saved validation-selected candidate.
    The function neither reads nor writes artifacts or evaluates test rows.
    """
    if set(train_indices) & set(validation_indices):
        raise ValueError("Training and validation indices must be disjoint.")
    candidate = baseline_record["candidates"][baseline_record["selected_candidate"]]
    parameters = candidate["parameters"]
    if candidate["validation"] != baseline_record["validation"]:
        raise ValueError("Selected candidate validation metrics do not match the baseline.")
    if parameters != {"max_iter": 100}:
        raise ValueError("Expected the saved 100-iteration classifier configuration.")
    classifier_parameters = baseline_model.named_steps["model"].get_params(deep=False)
    if classifier_parameters != candidate["classifier_parameters"]:
        raise ValueError("Baseline model parameters do not match the saved record.")
    baseline = {
        "feature_policy": "all",
        "effective_feature_names": list(effective_features()),
        "effective_feature_count": len(effective_features()),
        "excluded_columns": [],
        "transformed_feature_count": len(baseline_model.named_steps["preprocess"].get_feature_names_out()),
        "classifier_parameters": classifier_parameters,
        "validation": baseline_record["validation"],
        "threshold_provenance": "validation F1, lowest threshold on ties",
        "training_seconds": candidate["training_seconds"],
        "data_partition": "validation",
    }
    X_train = frame.iloc[train_indices].loc[:, list(PREDICTORS)]
    X_validation = frame.iloc[validation_indices].loc[:, list(PREDICTORS)]
    y = frame.binary_target.to_numpy(copy=False)
    experiments = {"baseline": baseline}
    comparisons = {}
    for name, config in CONFIGURATIONS.items():
        pipeline = build_pipeline("hist_gradient_boosting", parameters, **config)
        if pipeline.named_steps["model"].get_params(deep=False) != classifier_parameters:
            raise ValueError("Variant classifier parameters differ from the baseline.")
        start = perf_counter()
        pipeline.fit(X_train, y[train_indices])
        duration = perf_counter() - start
        probabilities = pipeline.predict_proba(X_validation)[:, 1]
        threshold = select_threshold(y[validation_indices], probabilities)
        metrics = evaluate(y[validation_indices], probabilities, threshold)
        names = list(effective_features(**config))
        experiments[name] = {
            "feature_policy": config["feature_policy"],
            "effective_feature_names": names,
            "effective_feature_count": len(names),
            "excluded_columns": list(PORT_COLUMNS) if name == "no_ports" else [],
            "transformed_feature_count": len(pipeline.named_steps["preprocess"].get_feature_names_out()),
            "classifier_parameters": classifier_parameters,
            "validation": metrics,
            "threshold_provenance": "validation F1, lowest threshold on ties",
            "training_seconds": duration,
            "data_partition": "validation",
        }
        differences = {key: metrics[key] - baseline["validation"][key] for key in (
            "accuracy", "precision", "recall", "f1", "false_positive_rate",
            "specificity", "roc_auc", "average_precision", "threshold",
        )}
        change = differences["average_precision"]
        direction = "increased" if change > 0 else "decreased" if change < 0 else "did not change"
        comparisons[f"{name}_vs_baseline"] = {
            "metric_differences": differences,
            "interpretation": f"Validation average precision {direction} by {abs(change):.12g}; this is an observed difference, not evidence of statistical significance.",
        }
        del pipeline
    return {"experiments": experiments, "comparisons": comparisons}
