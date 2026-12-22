"""Passage audits retain stored evidence and use the batched claim reader."""

from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

from newstrace.api.app import create_app
from newstrace.claims.anchors import build_evidence_audit
from newstrace.claims.evidence import load_claims, persist_claims
from newstrace.db import get_engine
from newstrace.models import Article, StoryCluster
from tests.integration.test_claim_loading import count_selects, seed_claims


def seed_passage(session):
    story = StoryCluster(display_title="Revenue research")
    article = Article(
        url="https://alpha.example/revenue",
        canonical_url="https://alpha.example/revenue",
        source_domain="alpha.example",
        title="Revenue report",
        description="Northwind said revenue reached 42 million dollars on Tuesday.",
        normalized_text_hash="text",
        normalized_title_hash="title",
    )
    session.add_all([story, article])
    session.flush()
    persist_claims(session, story.id, [article])
    session.commit()
    return story.id, article.id


def test_persisted_claims_change_from_match_to_review_without_repair(session):
    story_id, article_id = seed_passage(session)
    with TestClient(create_app()) as client:
        response = client.get(f"/stories/{story_id}/evidence-audit")
        assert response.status_code == 200
        before = response.json()
        assert before["exact_match_count"] == before["evidence_count"] > 0
        assert before["issue_count"] == 0
        old_claims = client.get(f"/stories/{story_id}/claims").json()
        article = session.get(Article, article_id)
        article.description = article.description.replace("42 million", "21 million")
        session.commit()
        # Keep the same evidence row, excerpt, stance and claim confidence.
        after = client.get(f"/stories/{story_id}/evidence-audit").json()
        assert after["issue_count"] == 1
        assert after["evidence_count"] == before["evidence_count"]
        item = next(e for e in after["evidence"] if e["status"] == "text_mismatch")
        assert "42 million" in item["stored_excerpt"]
        assert "21 million" in item["current_passage"]
        assert item["url"] == article.url
        assert item["article_id"] == article_id
        assert item["stance"] == "reports"
        assert client.get(f"/stories/{story_id}/claims").json() == old_claims
        assert item["evidence_id"] in [e["evidence_id"] for e in before["evidence"]]


def test_cold_audit_never_writes_and_normalizes_each_article_once(session, monkeypatch):
    from newstrace.claims import anchors

    story_id, _, _ = seed_claims(session, 40)
    original = anchors.normalize_unicode
    calls = []
    monkeypatch.setattr(
        anchors, "normalize_unicode", lambda text: (calls.append(text), original(text))[1]
    )
    mutations = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().split()[0].upper() in ("INSERT", "UPDATE", "DELETE"):
            mutations.append(statement)

    engine = get_engine()
    event.listen(engine, "before_cursor_execute", record)
    try:
        with Session(engine) as reader, count_selects() as reads:
            report = build_evidence_audit(story_id, load_claims(reader, story_id))
            report.model_dump_json()
            reader.commit()
        assert len(reads) == 2
        assert len(calls) == 3
        assert not mutations
        assert report.claim_count == 40
        assert report.claims_without_evidence == 1
    finally:
        event.remove(engine, "before_cursor_execute", record)


def test_large_endpoint_budget_includes_every_evidence_row(session):
    story_id, ids, evidence = seed_claims(session, 1201)
    with TestClient(create_app()) as client, count_selects() as reads:
        response = client.get(f"/stories/{story_id}/evidence-audit")
    assert response.status_code == 200
    assert len(reads) == 3
    body = response.json()
    assert body["schema_version"] == 1
    assert body["claim_count"] == len(ids)
    assert body["claims_without_evidence"] == 1
    assert body["evidence_count"] == sum(map(len, evidence.values()))
    assert [e["evidence_id"] for e in body["evidence"]] == [
        eid for cid in ids for eid in evidence[cid]
    ]
    assert any(e["is_near_duplicate"] for e in body["evidence"])
    assert "normalize_unicode(Article.body_text)" in body["coordinate_system"]


def test_empty_and_unknown_stories(session):
    story = StoryCluster(display_title="Empty")
    session.add(story)
    session.commit()
    with TestClient(create_app()) as client:
        with count_selects() as reads:
            body = client.get(f"/stories/{story.id}/evidence-audit").json()
        assert len(reads) <= 2
        assert body["evidence_count"] == body["claim_count"] == body["issue_count"] == 0
        with count_selects() as reads:
            assert client.get("/stories/999999/evidence-audit").status_code == 404
        assert len(reads) == 1


def test_article_fallback_and_historical_citation_are_explicit(session):
    story_id, article_id = seed_passage(session)
    # No current membership is needed to preserve a historical claim citation.
    article = session.get(Article, article_id)
    original = article.description
    article.excerpt = original
    article.description = "An unused description."
    article.is_near_duplicate = True
    session.commit()
    with TestClient(create_app()) as client:
        body = client.get(f"/stories/{story_id}/evidence-audit").json()
        assert body["issue_count"] == 0
        assert all(e["is_near_duplicate"] for e in body["evidence"])
        article.excerpt = "The excerpt now supersedes the original description."
        session.commit()
        assert client.get(f"/stories/{story_id}/evidence-audit").json()["issue_count"] > 0


def test_real_persistence_truncation_is_not_misreported_as_an_exact_match(session):
    story_id, article_id = seed_passage(session)
    article = session.get(Article, article_id)
    article.description = "Northwind said " + "extraordinary " * 40 + "revenue reached 42 million."
    persist_claims(session, story_id, [article])
    session.commit()
    report = build_evidence_audit(story_id, load_claims(session, story_id))
    assert report.prefix_match_count == 1
    prefix = next(e for e in report.evidence if e.status == "prefix_match")
    assert len(prefix.stored_excerpt) <= 400
    assert prefix.current_passage.endswith("42 million.")
    # Historical evidence from the earlier article text remains and needs review.
    assert report.issue_count > 0


def test_missing_article_evidence_is_retained_by_reader(session):
    story_id, article_id = seed_passage(session)
    # Simulate a damaged legacy database with referential enforcement disabled.
    with get_engine().connect() as connection:
        connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
        connection.exec_driver_sql("DELETE FROM articles WHERE id=?", (article_id,))
        connection.commit()
        connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    with Session(get_engine()) as reader:
        report = build_evidence_audit(story_id, load_claims(reader, story_id))
        assert report.evidence_count > 0
        assert report.issue_count == report.evidence_count
        assert all(e.status == "missing_article" for e in report.evidence)
        assert all(e.article_id == article_id and e.url is None for e in report.evidence)
