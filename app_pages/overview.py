import streamlit as st

from app_pages.common import LABELS, dataset, results
from sentinel_ml.features import PREDICTORS


def render():
    st.title("SentinelML")
    st.write(
        "Explore IoT traffic, compare intrusion detectors and test predictions on network-flow records."
    )
    try:
        frame, experiment = dataset(), results()
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    winner = experiment["selection"]["selected_model"]
    metrics = experiment["test_selected_model"]
    cols = st.columns(4)
    cols[0].metric("Curated flows", f"{len(frame):,}")
    cols[1].metric("Predictors", len(PREDICTORS))
    cols[2].metric("Classifiers", len(experiment["models"]))
    cols[3].metric("Selected classifier", LABELS[winner])
    st.subheader("Research objective")
    st.write(
        "How far can a binary IoT intrusion detector reduce false alarms on benign traffic while retaining attack recall under leakage-aware validation?"
    )
    st.write(
        "Recall measures attacks detected; the false-positive rate measures benign flows incorrectly flagged. Both matter when alerts require human attention."
    )
    a, b, c = st.columns(3)
    a.metric("Attack recall · test", f"{metrics['recall']:.4%}")
    b.metric("False-positive rate · test", f"{metrics['false_positive_rate']:.4%}")
    c.metric("Malicious flows", f"{frame.binary_target.mean():.2%}")
    st.caption(
        "Classes: benign (0) and malicious (1). Source: RT-IoT2022, UCI Machine Learning Repository."
    )
    st.markdown(
        "Use the navigation to explore the data, inspect preprocessing, compare models, run predictions or train one bounded configuration."
    )
    st.info(
        "Results describe the curated dataset and are not independently verified on traffic from other environments."
    )
