"""Read-only API, bounded external references and actual ingestion provenance."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from newstrace.api.app import create_app
from newstrace.models import ClusterMembership, StoryCluster
from newstrace.provenance import story_provenance, trace_copy_path
from newstrace.stories import load_story
from tests.unit.test_provenance import bundle, report


def store_story(session, articles, *, story_id=1):
    story = StoryCluster(id=story_id, display_title="Copy provenance", article_count=len(articles))
    session.add(story)
    parents = {a.id: a.duplicate_of_article_id for a in articles}
    for article in articles:
        article.duplicate_of_article_id = None
    session.add_all(articles)
    session.flush()
    for article in articles:
        article.duplicate_of_article_id = parents[article.id]
    session.add_all(
        [
            ClusterMembership(story_cluster_id=story_id, article_id=a.id, similarity=0.9)
            for a in articles
        ]
    )
    session.commit()
    return story


def test_endpoint_exposes_real_ingestion_copy_evidence(api_client, populated_session):
    stories = api_client.get("/stories").json()
    story = next(s for s in stories if s["duplicate_count"])
    response = api_client.get(f"/stories/{story['id']}/provenance")
    assert response.status_code == 200
    audit = response.json()
    assert audit["article_count"] == story["article_count"]
    assert audit["marked_copy_count"] == audit["resolved_copy_count"] == 1
    assert audit["unresolved_copy_count"] == 0
    copy = next(a for a in audit["articles"] if a["is_near_duplicate"])
    assert copy["duplicate_reason"]
    assert 0 <= copy["duplicate_similarity"] <= 1
    entry = next(e for e in audit["entries"] if e["article_id"] == copy["id"])
    assert entry["status"] == "resolved"
    assert entry["reference_article_id"] == copy["duplicate_of_article_id"]
    assert len(audit["families"]) == 1
    assert api_client.get("/stories/999999/provenance").status_code == 404


def test_api_is_model_free_read_only_and_handles_empty_stories(session, monkeypatch):
    from newstrace.representations import embedder

    def forbidden(*args, **kwargs):
        raise AssertionError("Provenance must not initialize an embedder")

    monkeypatch.setattr(embedder, "get_embedder", forbidden)
    store_story(session, [])
    before = session.get(StoryCluster, 1).updated_at
    with TestClient(create_app()) as client:
        assert "/stories/{story_id}/provenance" in client.get("/openapi.json").json()["paths"]
        for _ in range(2):
            response = client.get("/stories/1/provenance")
            assert response.status_code == 200
            assert response.json()["articles"] == response.json()["entries"] == []
    session.expire_all()
    assert session.get(StoryCluster, 1).updated_at == before
    assert not session.new and not session.dirty and not session.deleted


def test_external_reference_is_visible_but_never_followed_or_counted_as_story_report(session):
    session.add(report(11))
    session.flush()
    session.add(report(10, 11, copy=True))
    session.flush()
    store_story(session, [report(1, 10, copy=True), report(2, 1, copy=True)])
    audit = story_provenance(session, load_story(session, 1))
    assert (audit.article_count, audit.marked_copy_count, audit.unresolved_copy_count) == (2, 2, 2)
    assert [a.id for a in audit.articles] == [1, 2, 10]
    assert audit.articles[-1].in_story is False
    assert [e.status for e in audit.entries] == ["outside_story", "outside_story"]
    assert audit.families == []
    path = trace_copy_path(audit, 2)
    assert (path.article_ids, path.stop) == ([2, 1, 10], "outside_story")
    with TestClient(create_app()) as client:
        response = client.get("/stories/1/provenance")
        assert response.status_code == 200
        assert response.json() == audit.model_dump(mode="json")
    with pytest.raises(ValueError, match="not in the audited story"):
        trace_copy_path(audit, 10)


@pytest.mark.parametrize("outside_count", [0, 1, 401, 801])
def test_external_reference_queries_are_batched_not_per_article(session, outside_count):
    parents = [report(i + 10000) for i in range(outside_count)]
    session.add_all(parents)
    session.commit()
    articles = [report(i + 1, i + 10000, copy=True) for i in range(outside_count)]
    # Repeated references must be fetched just once, not once per copy.
    if outside_count:
        articles.extend(
            [report(outside_count + 1, 10000, copy=True), report(outside_count + 2, 1, copy=True)]
        )
    queries = []

    def record(conn, cursor, statement, parameters, context, executemany):
        queries.append(statement)

    event.listen(session.get_bind(), "before_cursor_execute", record)
    try:
        audit = story_provenance(session, bundle(articles))
    finally:
        event.remove(session.get_bind(), "before_cursor_execute", record)
    assert len(queries) == math.ceil(outside_count / 400)
    assert all(query.lstrip().upper().startswith("SELECT") for query in queries)
    assert len(audit.articles) == len(articles) + outside_count
    assert audit.unresolved_copy_count == len(articles)
    assert not session.new and not session.dirty and not session.deleted


def test_deleted_parent_is_explicitly_unresolved_with_detection_evidence_preserved(session):
    from sqlalchemy import delete

    from newstrace.models import Article

    store_story(session, [report(1), report(2, 1, copy=True)])
    session.execute(delete(Article).where(Article.id == 1))
    session.commit()
    with TestClient(create_app()) as client:
        body = client.get("/stories/1/provenance").json()
    assert body["article_count"] == body["marked_copy_count"] == body["unresolved_copy_count"] == 1
    assert body["entries"][0]["status"] == "missing_parent"
    assert body["articles"][0]["duplicate_of_article_id"] is None
    assert body["articles"][0]["duplicate_reason"] == "exact_text"
    assert body["articles"][0]["duplicate_similarity"] == 1.0


def test_nonempty_api_audit_does_not_initialize_models_or_repair_cycles(session, monkeypatch):
    from newstrace.models import Article
    from newstrace.representations import embedder

    store_story(session, [report(1, 2, copy=True), report(2, 1, copy=True)])

    def forbidden(*args, **kwargs):
        raise AssertionError("No encoder needed to inspect recorded detections")

    monkeypatch.setattr(embedder, "get_embedder", forbidden)
    with TestClient(create_app()) as client:
        for _ in range(2):
            response = client.get("/stories/1/provenance")
            assert response.status_code == 200
            assert [e["status"] for e in response.json()["entries"]] == ["cycle", "cycle"]
    session.expire_all()
    assert session.get(Article, 1).duplicate_of_article_id == 2
    assert session.get(Article, 2).duplicate_of_article_id == 1
