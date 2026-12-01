"""Train bounded candidate pipelines using a held-out validation partition."""

from time import perf_counter

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sentinel_ml.data import SEED
from sentinel_ml.evaluation import evaluate, select_threshold
from sentinel_ml.features import PREDICTORS, FeatureBuilder
from sentinel_ml.preprocessing import make_preprocessor

# Candidates share one validation partition; no model is fitted on validation rows.
CANDIDATES = {
    "logistic": [{"C": 0.1}, {"C": 1.0}],
    "random_forest": [{"max_depth": 12}, {"max_depth": 18}],
    "hist_gradient_boosting": [{"max_iter": 60}, {"max_iter": 100}],
}


def build_pipeline(model, parameters, engineered=False, feature_policy="all"):
    """Build an unfitted feature, preprocessing and classifier pipeline."""
    if model == "logistic":
        classifier = LogisticRegression(max_iter=500, random_state=SEED, **parameters)
    elif model == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=30,
            min_samples_leaf=2,
            n_jobs=1,
            random_state=SEED,
            **parameters,
        )
    elif model == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            random_state=SEED, early_stopping=False, **parameters
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    return Pipeline(
        [
            ("features", FeatureBuilder(engineered=engineered, feature_policy=feature_policy)),
            ("preprocess", make_preprocessor(model, engineered=engineered, feature_policy=feature_policy)),
            ("model", classifier),
        ]
    )


def train_models(frame, partitions, engineered=False):
    """Fit candidates on train rows, select each by validation average precision.

    Returns best fitted pipelines and records, including all candidate timings and scores.
    Each retained model's decision threshold maximizes F1 on the same validation partition.
    """
    train = partitions["train"]
    validation = partitions["validation"]
    X_train = frame.iloc[train].loc[:, list(PREDICTORS)]
    X_validation = frame.iloc[validation].loc[:, list(PREDICTORS)]
    y = frame.binary_target.to_numpy(copy=False)
    models, records = {}, {}
    for name, candidates in CANDIDATES.items():
        results = []
        best_score = -1.0
        for parameters in candidates:
            pipeline = build_pipeline(name, parameters, engineered)
            start = perf_counter()
            pipeline.fit(X_train, y[train])
            seconds = perf_counter() - start
            probabilities = pipeline.predict_proba(X_validation)[:, 1]
            threshold = select_threshold(y[validation], probabilities)
            metrics = evaluate(y[validation], probabilities, threshold)
            results.append(
                {
                    "parameters": parameters,
                    "classifier_parameters": pipeline.named_steps["model"].get_params(
                        deep=False
                    ),
                    "training_seconds": seconds,
                    "validation": metrics,
                }
            )
            print(
                f"{name} {parameters}: average precision {metrics['average_precision']:.6f}, fit {seconds:.1f}s",
                flush=True,
            )
            if metrics["average_precision"] > best_score:
                best_score = metrics["average_precision"]
                models[name] = pipeline
                selected = len(results) - 1
        records[name] = {
            "selected_candidate": selected,
            "candidates": results,
            "validation": results[selected]["validation"],
        }
    return models, records
