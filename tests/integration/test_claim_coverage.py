"""Real API population, complete exports, bounded reads and live membership."""

from fastapi.testclient import TestClient
from sqlalchemy import delete, event, select
from sqlalchemy.orm import Session

from newstrace.api.app import create_app
from newstrace.claims.coverage import build_claim_coverage
from newstrace.claims.evidence import load_claims
from newstrace.db import get_engine
from newstrace.models import Article, Claim, ClaimEvidence, ClusterMembership, StoryCluster
from newstrace.stories import load_story


def seed_map(session, claim_count=45, source_count=11):
    story = StoryCluster(display_title="Evidence map regression", article_count=source_count + 2)
    session.add(story)
    session.flush()
    articles = []
    for i in range(source_count + 3):
        a = Article(
            url=f"https://source{i:02}.example/report",
            canonical_url=f"https://example.com/{i}",
            source_domain=f"source{i:02}.example" if i != source_count + 1 else " ",
            title=f"Report {i}",
            normalized_text_hash=str(i),
            normalized_title_hash=str(i),
            is_near_duplicate=i == source_count,
        )
        session.add(a)
        session.flush()
        articles.append(a)
        if i != source_count + 2:
            session.add(
                ClusterMembership(story_cluster_id=story.id, article_id=a.id, similarity=0.8)
            )
    claims = []
    for i in range(claim_count):
        claim = Claim(story_cluster_id=story.id, normalized_claim=f"Claim {i}", claim_hash=str(i))
        session.add(claim)
        session.flush()
        claims.append(claim)
        # Zero, one, or two domains; last three records are always excluded.
        for j in [*range(i % 3), source_count, source_count + 1, source_count + 2]:
            session.add(
                ClaimEvidence(
                    claim_id=claim.id,
                    article_id=articles[j].id,
                    excerpt=f"Full passage {i}/{j}",
                    stance="disputes" if j == 1 else "reports",
                )
            )
    session.commit()
    return story.id, [c.id for c in claims], [a.id for a in articles]


def test_claim_map_api_complete_sparse_population_and_no_writes(session):
    story_id, claim_ids, _ = seed_map(session)
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    engine = get_engine()
    with TestClient(create_app()) as client:
        event.listen(engine, "before_cursor_execute", record)
        try:
            response = client.get(f"/stories/{story_id}/claim-coverage")
        finally:
            event.remove(engine, "before_cursor_execute", record)
        assert response.status_code == 200
        body = response.json()
        assert body["schema_version"] == 1
        assert len(body["claims"]) == len(claim_ids) == 45
        assert len(body["sources"]) == 11  # Includes sources with no extracted evidence.
        assert body["excluded_evidence_counts"] == {
            "near_duplicate": 45,
            "outside_story": 45,
            "unknown_domain": 45,
        }
        assert body["evidence_count"] == 180
        assert [c["claim_id"] for c in body["claims"]] == sorted(
            claim_ids, key=lambda i: ((i - claim_ids[0]) % 3, i)
        )
        assert len([s for s in statements if s.lstrip().upper().startswith("SELECT")]) == 4
        assert not any(
            s.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for s in statements
        )
        with Session(engine) as reader:
            expected = build_claim_coverage(
                load_story(reader, story_id), load_claims(reader, story_id)
            )
            assert body == expected.model_dump(mode="json")
        assert client.get("/stories/999999/claim-coverage").status_code == 404
        assert client.get(f"/stories/{story_id}/claims").status_code == 200


def test_live_membership_domain_and_copy_changes(session):
    story_id, claims, article_ids = seed_map(session, claim_count=3)
    with TestClient(create_app()) as client:
        url = f"/stories/{story_id}/claim-coverage"
        before = client.get(url).json()
        row = next(c for c in before["claims"] if c["claim_id"] == claims[2])
        assert row["domain_count"] == 2
        session.execute(
            delete(ClusterMembership).where(ClusterMembership.article_id == article_ids[1])
        )
        a = session.get(Article, article_ids[0])
        a.source_domain = " Changed.EXAMPLE "
        session.commit()
        after = client.get(url).json()
        row = next(c for c in after["claims"] if c["claim_id"] == claims[2])
        assert row["domain_count"] == 1
        assert row["cells"][0]["domain"] == "changed.example"
        assert any(
            e["eligibility"] == "outside_story" and e["article_id"] == article_ids[1]
            for e in row["evidence"]
        )
        a.is_near_duplicate = True
        session.commit()
        row = next(c for c in client.get(url).json()["claims"] if c["claim_id"] == claims[2])
        assert row["domain_count"] == 0
        assert row["cells"] == []


def test_empty_story_and_claim_without_evidence(session):
    story_id, claims, _ = seed_map(session, claim_count=1, source_count=0)
    session.execute(delete(ClaimEvidence))
    session.execute(delete(ClusterMembership))
    session.commit()
    with TestClient(create_app()) as client:
        body = client.get(f"/stories/{story_id}/claim-coverage").json()
        assert body["sources"] == []
        assert body["claims"][0]["claim_id"] == claims[0]
        assert body["claims"][0]["evidence"] == []
        session.execute(delete(Claim))
        session.commit()
        body = client.get(f"/stories/{story_id}/claim-coverage").json()
        assert body["claims"] == []
        assert body["evidence_count"] == body["member_article_count"] == 0


def test_many_claims_keep_four_reads_and_all_rows(session):
    story_id, ids, _ = seed_map(session, claim_count=1201, source_count=2)
    statements = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    engine = get_engine()
    with TestClient(create_app()) as client:
        event.listen(engine, "before_cursor_execute", record)
        try:
            body = client.get(f"/stories/{story_id}/claim-coverage").json()
        finally:
            event.remove(engine, "before_cursor_execute", record)
    assert len(statements) == 4
    assert {c["claim_id"] for c in body["claims"]} == set(ids)
    assert session.scalar(select(Claim).limit(1)) is not None
