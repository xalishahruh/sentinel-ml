"""Check the comparison chart and the meaning of saved validation results."""

import json

from streamlit.testing.v1 import AppTest


def test_metric_chart_uses_automatic_scale():
    app = AppTest.from_string(
        "from app_pages.model_comparison import render\nrender()", default_timeout=60
    ).run()
    for metric in ("false_positive_rate", "average_precision"):
        app.selectbox[0].select(metric).run()
        assert not app.exception
        spec = json.loads(app.get("plotly_chart")[0].proto.spec)
        assert spec["data"][0]["type"] == "scatter"
        assert spec["layout"]["yaxis"].get("range") is None
        assert any("zoomed" in caption.value for caption in app.caption)


def test_baseline_caption_identifies_selected_algorithm():
    app = AppTest.from_string(
        "from app_pages.training_evaluation import render\nrender()", default_timeout=60
    ).run()
    for model, label in (
        ("logistic", "Logistic Regression"),
        ("random_forest", "Random Forest"),
        ("hist_gradient_boosting", "HistGradientBoosting"),
    ):
        app.selectbox[0].select(model).run()
        assert not app.exception
        assert any(
            label in caption.value and "validation results" in caption.value
            for caption in app.caption
        )


def test_csv_upload_rejects_shifted_or_incomplete_rows():
    from io import BytesIO

    import pytest

    from app_pages.prediction import read_upload

    for data in (b"a,b\n1,2,3\n", b"a,b\n1\n", b'a,b\n"unclosed,2'):
        upload = BytesIO(data)
        upload.size = len(data)
        with pytest.raises(ValueError):
            read_upload(upload)
