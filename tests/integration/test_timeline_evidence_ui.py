"""Actual Story-page selection, passage evidence, export and live changes."""

import json
from pathlib import Path

import pytest

from newstrace.models import Article
from tests.integration.test_timeline_evidence import seed_comparison_story


@pytest.fixture
def comparison_story(session):
    return seed_comparison_story(session)


def story_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    return AppTest.from_string(
        f"import runpy\nrunpy.run_path({str(path)!r})['page_story_detail']()",
        default_timeout=30,
    ).run()


def test_story_inspector_shows_match_and_downloads_all_entries(
    session, comparison_story, monkeypatch
):
    streamlit = pytest.importorskip("streamlit")

    captured = []
    download = streamlit.download_button

    def capture(label, data, *args, **kwargs):
        if label == "Download timeline evidence (JSON)":
            captured.append(json.loads(data))
        return download(label, data, *args, **kwargs)

    monkeypatch.setattr(streamlit, "download_button", capture)
    story_id, ids = comparison_story
    app = story_app()
    assert not app.exception
    assert any("No eligible preceding sentences" in item.value for item in app.info)
    app.selectbox(key=f"timeline-evidence-{story_id}-report").select(ids[2]).run()
    assert not app.exception
    assert any("Jaccard 0.6667" in item.value for item in app.caption)
    assert any("chronology is unknown" in item.value for item in app.caption)
    assert any(item.value == "Alpha beta gamma delta epsilon zeta." for item in app.text)
    assert any(item.value == "Gamma delta epsilon zeta." for item in app.text)
    assert app.get("link_button")[0].proto.url == "https://source1.example/report"
    assert len(captured[-1]["entries"]) == 4  # selection never narrows the export
    assert captured[-1]["generated_at_utc"].endswith("+00:00")
    app.selectbox(key=f"timeline-evidence-{story_id}-{ids[2]}-sentence").select(1).run()
    assert not app.exception
    assert any("no novelty classification attempted" in item.value for item in app.info)
    assert not app.get("link_button")
    assert len(captured[-1]["entries"]) == 4


def test_story_inspector_recovers_from_removed_sentence_and_report(session, comparison_story):
    story_id, ids = comparison_story
    app = story_app()
    app.selectbox(key=f"timeline-evidence-{story_id}-report").select(ids[2]).run()
    key = f"timeline-evidence-{story_id}-{ids[2]}-sentence"
    app.selectbox(key=key).select(1).run()
    session.get(Article, ids[2]).description = "Gamma delta epsilon zeta."
    session.commit()
    app.run()
    assert not app.exception
    assert app.selectbox(key=key).value == 0
    session.delete(session.get(Article, ids[2]))
    session.commit()
    app.run()
    assert not app.exception
    assert app.selectbox(key=f"timeline-evidence-{story_id}-report").value == ids[0]


def test_inspector_does_not_offer_unsafe_compared_source_links(session, comparison_story):
    story_id, ids = comparison_story
    session.get(Article, ids[1]).url = "javascript:alert(1)"
    session.commit()
    app = story_app()
    app.selectbox(key=f"timeline-evidence-{story_id}-report").select(ids[2]).run()
    assert not app.exception
    assert any("Jaccard 0.6667" in item.value for item in app.caption)
    assert not app.get("link_button")


def test_duplicate_only_story_has_export_and_no_inspector_choices(session, comparison_story):
    _, ids = comparison_story
    for aid in ids:
        session.get(Article, aid).is_near_duplicate = True
    session.commit()
    app = story_app()
    assert not app.exception
    assert any("No non-duplicate report sentences" in item.value for item in app.info)
    assert not any(item.label == "Report to inspect" for item in app.selectbox)
    assert any(
        item.proto.label == "Download timeline evidence (JSON)"
        for item in app.get("download_button")
    )
