"""Inspect stored/current passages and changing live evidence on the real page."""

from pathlib import Path

import pytest
from sqlalchemy import select

from newstrace.models import ClaimEvidence
from tests.integration.test_evidence_audit import seed_passage


def story_app(story_id):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    source = path.read_text().rsplit("\nmain()", 1)[0]
    app = AppTest.from_string(source + "\npage_story_detail()\n", default_timeout=30)
    app.query_params["story"] = str(story_id)
    return app.run()


def test_inspector_filters_and_displays_stored_and_changed_passages(session):
    story_id, article_id = seed_passage(session)
    app = story_app(story_id)
    assert not app.exception
    assert any(m.label == "Needs review" and m.value == "0" for m in app.metric)
    assert any("Clear the filter" in i.value for i in app.info)
    app.checkbox(key="anchor_issues").uncheck().run()
    assert not app.exception
    assert any(i.value == "Exact passage matches" for i in app.info)
    assert any("42 million" in t.value for t in app.text)
    assert len(app.get("download_button")) == 1
    assert app.get("link_button")[0].proto.url == "https://alpha.example/revenue"

    from newstrace.models import Article

    article = session.get(Article, article_id)
    article.description = article.description.replace("42 million", "21 million")
    session.commit()
    app.checkbox(key="anchor_issues").check().run()
    assert not app.exception
    assert any(m.label == "Needs review" and m.value == "1" for m in app.metric)
    assert any("need review" in w.value for w in app.warning)
    assert any("42 million" in t.value for t in app.text)
    assert any("21 million" in t.value for t in app.text)
    assert any("differs from current" in i.value for i in app.info)
    assert any("current local article text" in c.value for c in app.caption)


def test_selected_evidence_can_disappear_without_breaking_inspector(session):
    story_id, _ = seed_passage(session)
    app = story_app(story_id)
    app.checkbox(key="anchor_issues").uncheck().run()
    key = f"anchor_evidence_{story_id}"
    evidence_id = app.selectbox(key=key).value
    row = session.get(ClaimEvidence, evidence_id)
    session.delete(row)
    session.commit()
    app.run()
    assert not app.exception
    if session.scalar(select(ClaimEvidence.id)) is None:
        assert any("No stored evidence" in i.value for i in app.info)
    else:
        assert app.selectbox(key=key).value != evidence_id


def test_unsafe_source_url_is_never_an_inspector_link(session):
    from newstrace.models import Article

    story_id, article_id = seed_passage(session)
    session.get(Article, article_id).url = "javascript:alert(1)"
    session.commit()
    app = story_app(story_id)
    app.checkbox(key="anchor_issues").uncheck().run()
    assert not app.exception
    assert not app.get("link_button")
