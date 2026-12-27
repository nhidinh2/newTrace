"""Persisted story -> timeline comparisons -> typed HTTP response."""

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from newstrace.api.app import create_app
from newstrace.models import Article, ClusterMembership, StoryCluster
from newstrace.schemas import TimelineResponse
from tests.conftest import BASE_TIME


def seed_comparison_story(session):
    story = StoryCluster(display_title="Inspectable reporting", article_count=4)
    session.add(story)
    session.flush()
    texts = [
        "Alpha beta gamma delta.",
        "Alpha beta gamma delta epsilon zeta.",
        "Gamma delta epsilon zeta. Brief update.",
        "Gamma delta epsilon zeta.",
    ]
    reports = []
    for i, text in enumerate(texts):
        article = Article(
            title="",
            description=text,
            url=f"https://source{i}.example/report",
            canonical_url=f"https://source{i}.example/report",
            source_domain=f"source{i}.example",
            published_at=BASE_TIME + timedelta(hours=i) if i != 2 else None,
            normalized_text_hash=f"text-{i}",
            normalized_title_hash=f"title-{i}",
            is_near_duplicate=i == 3,
        )
        session.add(article)
        session.flush()
        session.add(ClusterMembership(article_id=article.id, story_cluster_id=story.id))
        reports.append(article)
    reports[-1].duplicate_of_article_id = reports[2].id
    session.commit()
    return story.id, [article.id for article in reports]


@pytest.fixture
def comparison_story(session):
    return seed_comparison_story(session)


def test_timeline_serializes_complete_inspectable_comparisons(session, comparison_story):
    story_id, ids = comparison_story
    with TestClient(create_app()) as client:
        response = client.get(f"/stories/{story_id}/timeline")
        assert response.status_code == 200
        body = response.json()
        parsed = TimelineResponse.model_validate(body)
        assert parsed.schema_version == 1
        assert parsed.novelty_threshold == 0.6
        assert parsed.min_sentence_tokens == 4
        assert "contradiction" in parsed.comparison_note
        assert "not proof" in parsed.note
        entries = {entry.article.id: entry for entry in parsed.entries}
        assert len(entries) == 4
        assert entries[ids[2]].sentence_assessments[0].best_match.article_id == ids[1]
        assert (
            entries[ids[2]].sentence_assessments[0].best_match.temporal_relation
            == "unknown_publication"
        )
        assert entries[ids[2]].sentence_assessments[1].status == "insufficient_tokens"
        assert entries[ids[3]].sentence_assessments == []
        assert entries[ids[3]].duplicate_of_article_id == ids[2]
        assert entries[ids[0]].is_first_report
        filtered = client.get(f"/stories/{story_id}/timeline?include_duplicates=false").json()
        assert len(filtered["entries"]) == 3
        assert [e for e in body["entries"] if not e["is_near_duplicate"]] == filtered["entries"]
        openapi = client.get("/openapi.json").json()
        assert "TimelineSentenceAssessment" in openapi["components"]["schemas"]


def test_cold_timeline_read_uses_two_selects_and_no_writes(session, comparison_story):
    story_id, _ = comparison_story
    session.expunge_all()
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.lstrip().split()[0].upper())

    with TestClient(create_app()) as client:
        event.listen(session.bind, "before_cursor_execute", capture)
        try:
            assert client.get(f"/stories/{story_id}/timeline").status_code == 200
        finally:
            event.remove(session.bind, "before_cursor_execute", capture)
    assert statements == ["SELECT", "SELECT"]


def test_timeline_recomputes_from_current_text_without_rewriting_rows(session, comparison_story):
    story_id, ids = comparison_story
    with TestClient(create_app()) as client:
        before = client.get(f"/stories/{story_id}/timeline").json()
        original = session.get(Article, ids[1])
        original.description = "Theta iota kappa lambda."
        session.commit()
        after = client.get(f"/stories/{story_id}/timeline").json()
    old = next(e for e in before["entries"] if e["article"]["id"] == ids[2])
    new = next(e for e in after["entries"] if e["article"]["id"] == ids[2])
    assert old["sentence_assessments"][0]["status"] == "lexical_overlap"
    assert new["sentence_assessments"][0]["status"] == "potentially_new"
    assert new["sentence_assessments"][0]["best_match"]["article_id"] == ids[0]
    assert session.get(Article, ids[2]).description == "Gamma delta epsilon zeta. Brief update."
    assert session.query(ClusterMembership).count() == 4


def test_empty_story_and_unknown_story(session):
    story = StoryCluster(display_title="No reports yet")
    session.add(story)
    session.commit()
    with TestClient(create_app()) as client:
        body = client.get(f"/stories/{story.id}/timeline").json()
        assert body["entries"] == []
        assert body["comparison_note"]
        assert client.get("/stories/999999/timeline").status_code == 404
