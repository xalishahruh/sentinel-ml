"""SentinelML interactive analysis and prediction."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from app_pages import (
    eda,
    model_comparison,
    overview,
    prediction,
    preprocessing,
    training_evaluation,
)

st.set_page_config(page_title="SentinelML", page_icon="◈", layout="wide")
pages = [
    st.Page(overview.render, title="Overview", url_path="overview", default=True),
    st.Page(eda.render, title="Data Exploration", url_path="exploration"),
    st.Page(preprocessing.render, title="Preprocessing", url_path="preprocessing"),
    st.Page(model_comparison.render, title="Model Comparison", url_path="comparison"),
    st.Page(prediction.render, title="Prediction", url_path="prediction"),
    st.Page(
        training_evaluation.render, title="Training and Evaluation", url_path="training"
    ),
]
st.navigation(pages).run()
