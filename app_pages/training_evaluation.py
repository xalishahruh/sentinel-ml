from time import perf_counter

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from app_pages.common import LABELS, confusion, dataset, model_selector, results
from sentinel_ml.data import SEED, split
from sentinel_ml.evaluation import evaluate, select_threshold
from sentinel_ml.features import PREDICTORS
from sentinel_ml.training import CANDIDATES, build_pipeline


def render():
    st.title("Training and Evaluation")
    st.write(
        "Fit one approved configuration on a reproducible stratified subset of the training partition. Its validation scores are not directly equivalent to the saved full-data baseline."
    )
    name = model_selector()
    options = CANDIDATES[name]
    parameters = st.selectbox("Candidate parameters", options, format_func=str)
    saved = st.session_state.get("training_result")
    if saved and (saved["model"] != name or saved["parameters"] != parameters):
        del st.session_state["training_result"]
    st.caption(
        "Training: 20,000 observations; validation: the original validation partition. The held-out test set is not used."
    )
    if st.button("Train model", type="primary"):
        try:
            frame = dataset()
            partitions = split(frame)
            y = frame.binary_target.to_numpy(copy=False)
            train_idx, _ = train_test_split(
                partitions["train"],
                train_size=20000,
                random_state=SEED,
                stratify=y[partitions["train"]],
            )
            validation_idx = partitions["validation"]
            pipeline = build_pipeline(name, parameters)
            with st.spinner("Training and evaluating on validation data…"):
                start = perf_counter()
                pipeline.fit(
                    frame.iloc[train_idx].loc[:, list(PREDICTORS)], y[train_idx]
                )
                elapsed = perf_counter() - start
                scores = pipeline.predict_proba(
                    frame.iloc[validation_idx].loc[:, list(PREDICTORS)]
                )[:, 1]
                threshold = select_threshold(y[validation_idx], scores)
                metrics = evaluate(y[validation_idx], scores, threshold)
            st.session_state["training_result"] = {
                "model": name,
                "parameters": parameters,
                "train": len(train_idx),
                "validation": len(validation_idx),
                "seconds": elapsed,
                "metrics": metrics,
            }
        except ValueError as exc:
            st.error(str(exc))
    saved = st.session_state.get("training_result")
    if saved:
        st.subheader("Interactive training-session results")
        st.write(
            f"{saved['model']} · {saved['parameters']} · {saved['train']:,} training / {saved['validation']:,} validation rows · {saved['seconds']:.2f} seconds"
        )
        st.dataframe(
            pd.DataFrame([saved["metrics"]]).drop(
                columns=["confusion_matrix", "support"]
            ),
            hide_index=True,
            width="stretch",
        )
        confusion(saved["metrics"]["confusion_matrix"])
    st.subheader("Saved full-data baseline")
    st.caption(
        f"These are the saved validation results for {LABELS[name]}, using its selected configuration and the full training partition. They are not results of the interactive training session."
    )
    baseline = results()["models"][name]["validation"]
    st.dataframe(
        pd.DataFrame([baseline]).drop(columns=["confusion_matrix", "support"]),
        hide_index=True,
        width="stretch",
    )
