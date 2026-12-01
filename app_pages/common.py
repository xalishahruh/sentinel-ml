"""Shared data and presentation utilities for the application."""

import hashlib
import json

import pandas as pd
import streamlit as st

from sentinel_ml.features import PREDICTORS
from sentinel_ml.inference import ROOT, load_model

LABELS = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


@st.cache_data
def results():
    return json.loads((ROOT / "artifacts/results/experiment.json").read_text())


@st.cache_data
def sensitivity():
    return json.loads((ROOT / "artifacts/results/sensitivity.json").read_text())


@st.cache_data
def dataset():
    path = ROOT / "data/processed/cleaned_dataset.parquet"
    if not path.exists():
        raise ValueError("The curated dataset is missing. Run git lfs pull.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != results()["processed_sha256"]:
        raise ValueError(
            "Dataset checksum mismatch. Check that the Git LFS file was downloaded."
        )
    frame = pd.read_parquet(path)
    if not set(PREDICTORS).issubset(frame.columns) or not {
        "binary_target",
        "Attack_type",
    }.issubset(frame.columns):
        raise ValueError("The curated dataset has an unexpected schema.")
    return frame


@st.cache_resource
def saved_model(name):
    return load_model(name)


def model_selector(label="Classifier", key=None):
    return st.selectbox(label, list(LABELS), format_func=LABELS.get, key=key)


def confusion(matrix):
    st.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual benign", "Actual malicious"],
            columns=["Predicted benign", "Predicted malicious"],
        ),
        width="stretch",
    )
