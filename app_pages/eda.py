import plotly.express as px
import streamlit as st

from app_pages.common import dataset
from sentinel_ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def render():
    st.title("Data Exploration")
    try:
        frame = dataset()
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    st.write(
        f"{len(frame):,} flows · {len(NUMERIC_FEATURES)} numerical and {len(CATEGORICAL_FEATURES)} categorical predictors."
    )
    mode = st.radio(
        "Traffic labels", ["Binary", "Original categories"], horizontal=True
    )
    labels = (
        frame.binary_target.map({0: "Benign", 1: "Malicious"})
        if mode == "Binary"
        else frame.Attack_type
    )
    counts = (
        labels.value_counts().rename_axis("Traffic class").reset_index(name="Flows")
    )
    counts["Percent"] = counts.Flows / len(frame) * 100
    st.plotly_chart(
        px.bar(
            counts,
            x="Traffic class",
            y="Flows",
            hover_data={"Percent": ":.2f"},
            title="Traffic distribution",
        ),
        width="stretch",
    )
    st.dataframe(counts, hide_index=True, width="stretch")
    st.subheader("Predictor distributions")
    st.write(
        "Compare a measurement by class. Large values are not automatically errors or attacks."
    )
    feature = st.selectbox(
        "Numerical predictor",
        ["flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "id.orig_p", "id.resp_p"],
    )
    by_class = st.checkbox("Compare traffic classes", value=True)
    # A fixed sample keeps the browser responsive and the displayed plot reproducible.
    sample = frame.sample(min(10000, len(frame)), random_state=42)[
        [feature, "binary_target"]
    ].copy()
    sample["Class"] = sample.binary_target.map({0: "Benign", 1: "Malicious"})
    st.plotly_chart(
        px.histogram(
            sample,
            x=feature,
            color="Class" if by_class else None,
            barmode="overlay",
            opacity=0.65,
            nbins=60,
            title="Sample of 10,000 flows",
        ),
        width="stretch",
    )
    st.subheader("Correlations")
    st.write(
        "Pearson correlation measures linear association, not causation. Constant fields have undefined correlation."
    )
    selected = st.multiselect(
        "Numerical predictors for correlation",
        list(NUMERIC_FEATURES),
        default=[
            "fwd_pkts_tot",
            "bwd_pkts_tot",
            "flow_duration",
            "id.orig_p",
            "id.resp_p",
        ],
        max_selections=12,
    )
    if len(selected) >= 2:
        corr = frame[selected].corr()
        st.plotly_chart(
            px.imshow(
                corr,
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Predictor correlations",
            ),
            width="stretch",
        )
    else:
        st.info("Choose at least two predictors.")
    st.subheader("Data preview")
    st.caption("The last two columns are labels, not predictors.")
    st.dataframe(
        frame[
            [
                "proto",
                "service",
                "flow_duration",
                "fwd_pkts_tot",
                "bwd_pkts_tot",
                "Attack_type",
                "binary_target",
            ]
        ].head(20),
        hide_index=True,
        width="stretch",
    )
