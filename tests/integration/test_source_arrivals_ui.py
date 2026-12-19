"""Exercise the actual activity toggle, chart/table and empty states."""

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"


@pytest.mark.parametrize("mode", ["mixed", "undated", "copies", "empty"])
def test_source_arrival_toggle_and_return_to_volume(mode: str) -> None:
    source = APP.read_text().rsplit("\nmain()", 1)[0]
    harness = """
from tests.unit.test_source_arrivals import article, bundle
reports = {
    "mixed": [article(1, "alpha.example", 18), article(2, "alpha.example", 20),
              article(3, "beta.example", 19), article(4, "undated.example", None),
              article(5, "wire.example", 17, copy=True), article(6, "", 18)],
    "undated": [article(1, "alpha.example", None)],
    "copies": [article(1, "wire.example", 18, copy=True)],
    "empty": [],
}[MODE]
render_story_activity(bundle(reports))
""".replace("MODE", repr(mode))
    app = AppTest.from_string(source + harness).run(timeout=20)
    assert not app.exception
    assert app.radio[0].value == "Article volume"
    app.radio[0].set_value("Source arrivals").run(timeout=20)
    assert not app.exception
    assert app.metric[0].label == "Observed domains"
    assert app.metric[0].value == {"mixed": "3", "undated": "1", "copies": "0", "empty": "0"}[mode]
    if mode in {"mixed", "undated"}:
        table = app.dataframe[0].value
        assert "url" in table
        assert table.iloc[0]["Source"] == "alpha.example"
        assert table.iloc[0]["Article"] == 1
        assert len(app.get("download_button")) == 1
    else:
        assert not app.dataframe
    if mode == "mixed":
        assert table.iloc[-1]["First observed (UTC)"] == "unknown time"
        assert not app.info
        charts = app.get("vega_lite_chart") or app.get("arrow_vega_lite_chart")
        chart = charts[0]
        assert "step-after" in chart.proto.spec
        spec = json.loads(chart.proto.spec)
        assert spec["encoding"]["x"]["field"] != spec["encoding"]["tooltip"][0]["field"]
    else:
        assert "No dated reports" in app.info[0].value
    app.radio[0].set_value("Article volume").run(timeout=20)
    assert not app.exception
    assert not app.metric
    assert not app.dataframe
