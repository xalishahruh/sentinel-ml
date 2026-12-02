"""Focused checks for saved inference, feature policies and model evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from sentinel_ml.evaluation import compare_models, evaluate, select_threshold
from sentinel_ml.features import FORWARD_SHARE, PORT_COLUMNS, PREDICTORS, FeatureBuilder
from sentinel_ml.inference import MODEL_NAMES, load_model, predict, validate_input
from sentinel_ml.training import build_pipeline


@pytest.fixture(scope="module")
def frame():
    return pd.read_parquet("data/processed/cleaned_dataset.parquet")


@pytest.fixture
def records(frame):
    return frame.iloc[[100, 0, 10]].loc[:, list(PREDICTORS)]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_inference_uses_recorded_threshold_and_row_order(name, records):
    metadata = json.loads(Path("artifacts/results/experiment.json").read_text())
    model, threshold = load_model(name)
    assert threshold == metadata["models"][name]["validation"]["threshold"]
    result = predict(records, name, model, threshold)
    scores = model.predict_proba(records)[:, 1]
    np.testing.assert_allclose(result.malicious_score, scores, rtol=0, atol=0)
    assert result.row_id.tolist() == records.index.tolist()
    assert result.predicted_class.tolist() == (scores >= threshold).astype(int).tolist()


@pytest.mark.parametrize(
    "kind, message",
    [
        ("missing", "fwd_pkts_tot"),
        ("extra", "binary_target"),
        ("duplicate", "Duplicate"),
        ("empty", "between 1"),
        ("nan", "flow_duration"),
        ("infinity", "flow_duration"),
        ("numeric_type", "flow_duration"),
        ("port", "id.orig_p"),
        ("category", "proto"),
    ],
)
def test_inference_rejects_malformed_inputs(records, kind, message):
    bad = records.copy()
    if kind == "missing":
        bad = bad.drop(columns="fwd_pkts_tot")
    elif kind == "extra":
        bad["binary_target"] = 1
    elif kind == "duplicate":
        bad = pd.concat([bad, bad.iloc[:, [0]]], axis=1)
    elif kind == "empty":
        bad = bad.iloc[:0]
    elif kind == "nan":
        bad["flow_duration"] = np.nan
    elif kind == "infinity":
        bad["flow_duration"] = np.inf
    elif kind == "numeric_type":
        bad["flow_duration"] = "not numeric"
    elif kind == "port":
        bad["id.orig_p"] = 65536
    elif kind == "category":
        bad["proto"] = ""
    with pytest.raises(ValueError, match=message):
        validate_input(bad)


def test_inference_rejects_corrupt_model(tmp_path, monkeypatch):
    from sentinel_ml import inference

    source = inference.ROOT
    target = tmp_path / "artifacts"
    (target / "models").mkdir(parents=True)
    (target / "results").mkdir()
    (target / "results/experiment.json").write_bytes(
        (source / "artifacts/results/experiment.json").read_bytes()
    )
    (target / "models/logistic.joblib").write_bytes(b"corrupt")
    monkeypatch.setattr(inference, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_model("logistic")


@pytest.mark.parametrize(
    "engineered, policy, count",
    [(False, "all", 83), (True, "all", 84), (False, "no_ports", 81)],
)
def test_feature_policies_and_preprocessor_exclude_ports(
    records, engineered, policy, count
):
    pipeline = build_pipeline(
        "hist_gradient_boosting",
        {"max_iter": 2},
        engineered=engineered,
        feature_policy=policy,
    )
    features = pipeline.named_steps["features"].fit_transform(records)
    assert features.shape[1] == count
    assert (FORWARD_SHARE in features) == engineered
    assert all(
        (port not in features) == (policy == "no_ports") for port in PORT_COLUMNS
    )
    transformed = pipeline.named_steps["preprocess"].fit_transform(features)
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    assert transformed.shape[1] == len(names)
    if policy == "no_ports":
        assert all(
            not any(name.endswith("__" + port) for name in names)
            for port in PORT_COLUMNS
        )


def test_zero_packet_share(records):
    records.loc[:, ["fwd_pkts_tot", "bwd_pkts_tot"]] = 0
    assert (
        FeatureBuilder(engineered=True).fit_transform(records)[FORWARD_SHARE] == 0
    ).all()


def test_thresholds_metrics_and_validation_selection():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.4, 0.4, 0.9]
    threshold = select_threshold(y, scores)
    assert threshold == 0.4
    metrics = evaluate(y, scores, threshold)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert metrics["false_positive_rate"] == metrics["specificity"] == 0.5
    assert metrics["support"] == {"benign": 2, "malicious": 2}
    assert (
        compare_models(
            {
                "b": {"validation": {"average_precision": 0.9}},
                "a": {"validation": {"average_precision": 0.9}},
            }
        )
        == "a"
    )


def test_pipeline_trains_only_on_supplied_rows(frame):
    # Use a small stratified sample and separate validation rows; no saved model is changed.
    sample, _ = train_test_split(
        frame, train_size=800, random_state=42, stratify=frame.binary_target
    )
    train, validation = train_test_split(
        sample, test_size=0.25, random_state=42, stratify=sample.binary_target
    )
    pipeline = build_pipeline("logistic", {"C": 1.0})
    pipeline.fit(train.loc[:, list(PREDICTORS)], train.binary_target)
    probabilities = pipeline.predict_proba(validation.loc[:, list(PREDICTORS)])[:, 1]
    metrics = evaluate(
        validation.binary_target,
        probabilities,
        select_threshold(validation.binary_target, probabilities),
    )
    assert sum(metrics["support"].values()) == len(validation)
    assert np.isfinite(probabilities).all()
