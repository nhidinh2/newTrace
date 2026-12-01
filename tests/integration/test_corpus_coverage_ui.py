"""Actual Health view coverage controls, including a shrinking live corpus."""

from pathlib import Path

import pytest
from sqlalchemy import delete

from newstrace.models import Article
from tests.integration.test_corpus_coverage import add_reports


def health_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    return AppTest.from_string(
        f"import runpy\nrunpy.run_path({str(path)!r})['page_health']()",
        default_timeout=30,
    ).run()


def coverage_frame(app):
    return next(frame.value for frame in app.dataframe if "Outside stories" in frame.value.columns)


def test_health_coverage_empty(session) -> None:
    app = health_app()
    assert not app.exception
    assert any("No stored articles to audit" in item.value for item in app.info)
    assert any(item.label == "Dated reports" and item.value == "0 / 0" for item in app.metric)
    assert not app.number_input


def test_health_coverage_pagination_and_live_shrink(session) -> None:
    add_reports(session, [f"source{i:02}.example" for i in range(31)])
    app = health_app()
    assert not app.exception
    assert len(coverage_frame(app)) == 25
    assert any(item.label == "Dated reports" and item.value == "16 / 31" for item in app.metric)
    assert any("not verified independence" in item.value for item in app.caption)
    app.number_input(key="coverage_page").set_value(2).run()
    assert not app.exception
    assert coverage_frame(app)["Source"].tolist() == [
        f"source{i:02}.example" for i in range(25, 31)
    ]
    app.selectbox(key="coverage_size").select(10).run()
    assert not app.exception
    assert app.number_input(key="coverage_page").value == 1
    app.number_input(key="coverage_page").set_value(4).run()
    assert len(coverage_frame(app)) == 1
    session.execute(delete(Article).where(Article.id > 3))
    session.commit()
    app.run()
    assert not app.exception
    assert app.number_input(key="coverage_page").value == 1
    assert len(coverage_frame(app)) == 3
    assert any("of 3" in item.value for item in app.caption)
    session.execute(delete(Article))
    session.commit()
    app.run()
    assert not app.exception
    assert any("No stored articles to audit" in item.value for item in app.info)


def test_health_handles_source_rows_disappearing_during_read(session, monkeypatch) -> None:
    from newstrace import coverage

    add_reports(session, ["alpha.example"])
    read = coverage.corpus_coverage

    def changed(*args, **kwargs):
        return read(*args, **kwargs).model_copy(update={"sources": []})

    monkeypatch.setattr(coverage, "corpus_coverage", changed)
    app = health_app()
    assert not app.exception
    assert any("Source coverage changed while reading" in item.value for item in app.info)
