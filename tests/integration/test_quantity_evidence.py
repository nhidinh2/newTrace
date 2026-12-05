"""Exercise numeric comparison through persisted claims and cited summary APIs."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from newstrace.api.app import create_app
from newstrace.claims.evidence import persist_claims
from newstrace.cli import app
from newstrace.models import Article, ClaimEvidence, ClusterMembership, StoryCluster


def story_with_values(
    session: Session, left: str, right: str
) -> tuple[StoryCluster, list[Article]]:
    story = StoryCluster(
        display_title="Atlas project cost", article_count=2, distinct_domain_count=2
    )
    session.add(story)
    session.flush()
    articles = []
    for i, value in enumerate([left, right], 1):
        article = Article(
            title="Project update",
            url=f"https://source{i}.example/project",
            canonical_url=f"https://source{i}.example/project",
            source_domain=f"source{i}.example",
            excerpt=f"Northwind Labs said the Atlas project will cost {value} this year.",
            normalized_text_hash=f"text-{i}",
            normalized_title_hash=f"title-{i}",
            published_at=datetime(2026, 12, 1, tzinfo=UTC) + timedelta(hours=i),
        )
        session.add(article)
        session.flush()
        session.add(
            ClusterMembership(article_id=article.id, story_cluster_id=story.id, similarity=0.9)
        )
        articles.append(article)
    session.flush()
    persist_claims(session, story.id, articles)
    session.commit()
    return story, articles


@pytest.mark.parametrize(
    ("left", "right", "disputed", "claim_status"),
    [
        ("$4.2 billion", "$4,200 million", False, "repeated"),
        ("USD 4.2 billion", "CAD 3.8 billion", False, "repeated"),
        ("USD 4.2 billion", "US$3,800 million", True, "single_source"),
        ("4.2 percent", "-4.2 percent", True, "unclear"),
    ],
)
def test_quantity_labels_and_summary_citations_reach_api(
    session, left, right, disputed, claim_status
) -> None:
    story, articles = story_with_values(session, left, right)
    with TestClient(create_app()) as client:
        response = client.get(f"/stories/{story.id}/claims")
        assert response.status_code == 200
        claims = response.json()["claims"]
        # The claims endpoint labels within-group evidence. Cross-group
        # disagreements are surfaced by the summary without merging passages.
        assert {claim["status"] for claim in claims} == {claim_status}
        assert {row["article_id"] for claim in claims for row in claim["evidence"]} == {
            a.id for a in articles
        }
        response = client.post(f"/summaries/story/{story.id}", json={"method": "extractive"})
        assert response.status_code == 200
        summary = response.json()["summary"]
        disagreements = [s for s in summary["statements"] if s["is_disputed"]]
        assert bool(disagreements) is disputed
        index = {row["evidence_id"]: row for row in summary["evidence"]}
        for statement in disagreements:
            assert statement["section"] == "disagreements_or_uncertainty"
            assert {index[eid]["article_id"] for eid in statement["evidence_ids"]} == {
                a.id for a in articles
            }
            assert all(
                index[eid]["url"].startswith("https://") for eid in statement["evidence_ids"]
            )


def test_refresh_reclassifies_existing_evidence_without_replacing_ids(session: Session) -> None:
    story, articles = story_with_values(session, "USD 4.2 billion", "CAD 3.8 billion")
    evidence = list(session.scalars(select(ClaimEvidence)))
    ids = {row.id for row in evidence}
    for row in evidence:
        row.stance = "disputes"  # legacy unit-only comparison marked these as disputed
    session.commit()
    for _ in range(2):
        persist_claims(session, story.id, articles)
        session.commit()
        refreshed = list(session.scalars(select(ClaimEvidence)))
        assert {row.id for row in refreshed} == ids
        assert {row.stance for row in refreshed} == {"supports"}


@pytest.mark.parametrize("selected_story", [False, True])
def test_cli_refresh_updates_legacy_labels_without_embedding(session, monkeypatch, selected_story):
    story, _ = story_with_values(session, "USD 4.2 billion", "CAD 3.8 billion")
    rows = list(session.scalars(select(ClaimEvidence)))
    ids = {row.id for row in rows}
    for row in rows:
        row.stance = "disputes"
    session.commit()

    def no_model(*args, **kwargs):
        raise AssertionError("claim refresh must not initialize an embedding model")

    monkeypatch.setattr("newstrace.representations.embedder.get_embedder", no_model)
    other = StoryCluster(display_title="Unselected story")
    session.add(other)
    session.commit()
    args = ["refresh-claims"] + (["--story-id", str(story.id)] if selected_story else [])
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert f"across {1 if selected_story else 2} stories" in result.output
    session.expire_all()
    assert {row.id for row in session.scalars(select(ClaimEvidence))} == ids
    assert {row.stance for row in session.scalars(select(ClaimEvidence))} == {"supports"}


@pytest.mark.parametrize("args", [["--story-id", "999999"], ["--story-id", "0"]])
def test_cli_refresh_rejects_missing_or_invalid_story(session, args):
    result = CliRunner().invoke(app, ["refresh-claims", *args])
    assert result.exit_code == 2


def test_cli_refresh_empty_corpus(session):
    result = CliRunner().invoke(app, ["refresh-claims"])
    assert result.exit_code == 0, result.output
    assert "0 claim groups across 0 stories" in result.output
