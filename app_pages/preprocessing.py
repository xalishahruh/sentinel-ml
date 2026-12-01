import json

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import dataset
from sentinel_ml.data import split
from sentinel_ml.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PORT_COLUMNS,
    PREDICTORS,
    FeatureBuilder,
    effective_features,
)
from sentinel_ml.inference import ROOT
from sentinel_ml.preprocessing import make_preprocessor


def render():
    st.title("Preprocessing")
    try:
        frame = dataset()
    except (ValueError, OSError) as exc:
        st.error(str(exc))
        st.stop()
    st.subheader("Data quality and curation")
    numeric = frame.loc[:, list(NUMERIC_FEATURES)]
    audit = json.loads((ROOT / "reports/data_audit.json").read_text())
    st.write(
        f"Missing cells: {frame.isna().sum().sum():,} · Non-finite numeric values: {(~np.isfinite(numeric.to_numpy())).sum():,} · Duplicate predictor vectors: {frame.duplicated(subset=list(PREDICTORS)).sum():,}"
    )
    st.write(
        f"Before modelling, {audit['ambiguous_rows']:,} conflicting-label observations and {audit['duplicate_rows_removed']:,} duplicate eligible vectors were removed. This changes the data distribution and may make classification easier."
    )
    st.write(
        f"Numerical predictors: {len(NUMERIC_FEATURES)}; categorical predictors: {', '.join(CATEGORICAL_FEATURES)}."
    )
    st.subheader("Partitions")
    parts = split(frame)
    counts = pd.DataFrame(
        {
            name: frame.iloc[idx].binary_target.value_counts().sort_index()
            for name, idx in parts.items()
        }
    ).rename(index={0: "Benign", 1: "Malicious"})
    st.dataframe(counts, width="stretch")
    st.caption(
        "Training fits transformations and classifiers; validation selects configurations and thresholds; test data measure the frozen choices."
    )
    st.subheader("Training pipeline")
    pre = make_preprocessor("logistic")
    st.write(
        f"Numeric: {pre.transformers[0][1].named_steps['impute'].strategy} imputation, plus scaling for Logistic Regression. Categorical: {pre.transformers[1][1].named_steps['impute'].strategy} imputation and one-hot encoding; unknown categories are ignored. Transformations are fitted on training rows only."
    )
    st.subheader("Feature policies")
    choice = st.radio(
        "Demonstration", ["Baseline", "Add forward packet share", "Exclude ports"]
    )
    engineered = choice == "Add forward packet share"
    policy = "no_ports" if choice == "Exclude ports" else "all"
    names = effective_features(engineered, policy)
    st.write(
        f"Effective features: **{len(names)}** · Excluded fields: {', '.join(PORT_COLUMNS) if policy == 'no_ports' else 'none'} · Added fields: {'forward_packet_share' if engineered else 'none'}"
    )
    st.caption("This demonstration does not change any saved classifier.")
    index = st.number_input("Example row", 0, len(frame) - 1, 0)
    raw = frame.iloc[[index]].loc[:, list(PREDICTORS)]
    transformed = FeatureBuilder(engineered=True).fit_transform(raw)
    st.write(
        "Forward packet share is forward packets divided by total forward and backward packets; a zero total gives zero."
    )
    st.dataframe(
        transformed[["fwd_pkts_tot", "bwd_pkts_tot", "forward_packet_share"]],
        hide_index=True,
    )
