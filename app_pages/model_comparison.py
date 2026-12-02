import pandas as pd
import plotly.express as px
import streamlit as st

from app_pages.common import LABELS, confusion, model_selector, results, sensitivity


def render():
    st.title("Model Comparison")
    experiment, sens = results(), sensitivity()
    st.write(
        "HistGradientBoosting was selected by validation average precision. Held-out results did not determine the winner."
    )
    part = st.radio(
        "Results partition", ["Validation", "Held-out test"], horizontal=True
    )
    metric_names = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "specificity",
        "roc_auc",
        "average_precision",
    ]
    rows = []
    for name, record in experiment["models"].items():
        metrics = (
            record["validation"]
            if part == "Validation"
            else experiment["test_models"][name]
        )
        rows.append(
            {
                "Classifier": LABELS[name],
                "Parameters": str(
                    record["candidates"][record["selected_candidate"]]["parameters"]
                ),
                **{k: metrics[k] for k in metric_names},
            }
        )
    table = pd.DataFrame(rows)
    st.dataframe(
        table.style.format({k: "{:.9f}" for k in metric_names}),
        hide_index=True,
        width="stretch",
    )
    metric = st.selectbox("Metric to compare", metric_names[1:], index=4)
    st.plotly_chart(
        px.scatter(
            table,
            x="Classifier",
            y=metric,
            title=f"{part}: {metric.replace('_', ' ')}",
            text=metric,
        ),
        width="stretch",
    )
    st.caption(
        "The vertical axis is zoomed to show differences; compare the exact values in the table above."
    )
    st.subheader("Candidate configurations")
    candidates = [
        {
            "Classifier": LABELS[name],
            "Parameters": str(c["parameters"]),
            "Validation average precision": c["validation"]["average_precision"],
        }
        for name, record in experiment["models"].items()
        for c in record["candidates"]
    ]
    st.dataframe(
        pd.DataFrame(candidates).style.format(
            {"Validation average precision": "{:.9f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Held-out confusion matrix")
    name = model_selector()
    confusion(experiment["test_models"][name]["confusion_matrix"])
    st.caption(
        "False positives are benign flows flagged as attacks; false negatives are missed attacks."
    )
    st.subheader("Validation feature sensitivity")
    rows = [
        {
            "Configuration": name,
            "Features": result["effective_feature_count"],
            **{
                k: result["validation"][k]
                for k in (
                    "average_precision",
                    "recall",
                    "false_positive_rate",
                    "f1",
                    "threshold",
                )
            },
        }
        for name, result in sens["experiments"].items()
    ]
    st.dataframe(
        pd.DataFrame(rows).style.format(
            {
                k: "{:.9f}"
                for k in (
                    "average_precision",
                    "recall",
                    "false_positive_rate",
                    "f1",
                    "threshold",
                )
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.dataframe(
        pd.DataFrame(
            {k: v["metric_differences"] for k, v in sens["comparisons"].items()}
        ).T,
        width="stretch",
    )
    st.write(
        "Packet share detected one extra attack but produced one extra false alarm. Removing ports missed two more attacks and produced three more false alarms. These small differences do not establish statistical significance or generalization."
    )
