import csv
import io

import pandas as pd
import streamlit as st

from app_pages.common import dataset, model_selector, saved_model
from sentinel_ml.features import PREDICTORS
from sentinel_ml.inference import MAX_ROWS, predict

MAX_BYTES = 5 * 1024 * 1024


def read_upload(upload):
    """Read a bounded CSV without allowing pandas to hide duplicate column names."""
    if upload.size > MAX_BYTES:
        raise ValueError("CSV file must be at most 5 MiB.")
    data = upload.getvalue()
    try:
        text = data.decode("utf-8-sig")
        rows = csv.reader(io.StringIO(text), strict=True)
        header = next(rows)
        if len(header) != len(set(header)):
            raise ValueError("Duplicate input columns are not allowed.")
        for line, row in enumerate(rows, start=2):
            if len(row) != len(header):
                raise ValueError(f"CSV record {line} has {len(row)} fields; expected {len(header)}.")
            if line > MAX_ROWS + 1:
                raise ValueError(f"CSV exceeds the {MAX_ROWS:,}-row limit.")
        return pd.read_csv(io.StringIO(text), nrows=MAX_ROWS + 1)
    except (
        csv.Error,
        UnicodeError,
        StopIteration,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ) as exc:
        raise ValueError(f"Could not read CSV: {exc}") from exc


def render():
    st.title("Prediction")
    st.write(
        "The model score describes the classifier output; it is not a calibrated real-world probability."
    )
    name = model_selector()
    try:
        model, threshold = saved_model(name)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    st.write(f"Validation-selected decision threshold: **{threshold:.9f}**")
    tab1, tab2 = st.tabs(["Dataset example", "CSV batch"])
    with tab1:
        try:
            frame = dataset()
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            st.stop()
        st.caption(
            "Examples are existing curated dataset records, not newly collected traffic. The known label is shown separately and is not a predictor."
        )
        row = st.number_input(
            "Example row position", min_value=0, max_value=len(frame) - 1, value=0
        )
        example = frame.iloc[[row]].loc[:, list(PREDICTORS)]
        st.dataframe(
            example.T.rename(columns={example.index[0]: "Value"}).astype(str),
            width="stretch",
        )
        if st.button("Predict example"):
            try:
                out = predict(example, name, model, threshold)
                st.dataframe(out, hide_index=True, width="stretch")
                st.caption(
                    f"Known dataset label: {'Malicious' if frame.iloc[row].binary_target else 'Benign'}"
                )
            except ValueError as exc:
                st.error(str(exc))
    with tab2:
        st.write(
            f"Upload UTF-8 CSV with exactly the 83 predictor columns, at most {MAX_ROWS:,} rows and 5 MiB. Do not include target columns."
        )
        upload = st.file_uploader("Predictor CSV", type=["csv"], max_upload_size=5)
        if upload is not None and st.button("Predict batch"):
            try:
                batch = read_upload(upload)
                output = predict(batch, name, model, threshold)
                st.dataframe(output, hide_index=True, width="stretch")
                st.download_button(
                    "Download predictions",
                    output.to_csv(index=False),
                    "predictions.csv",
                    "text/csv",
                )
            except ValueError as exc:
                st.error(str(exc))
