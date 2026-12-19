"""Public source-arrival endpoint over isolated persisted story membership."""

from dataclasses import asdict

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.api.app import create_app
from newstrace.models import Article, ClusterMembership, StoryCluster
from newstrace.source_arrivals import build_source_arrivals
from newstrace.stories import load_story
from tests.unit.test_source_arrivals import article


def test_source_arrivals_endpoint_matches_service_and_preserves_membership(
    session: Session,
) -> None:
    reports = [
        article(1, "alpha.example", 18),
        article(2, "alpha.example", 20),
        article(3, "beta.example", 19),
        article(4, "gamma.example", None),
        article(5, "wire.example", 17, copy=True),
        article(6, "", 18),
    ]
    session.add_all([StoryCluster(id=1, display_title="Coverage spreads"), *reports])
    session.flush()
    session.add_all([ClusterMembership(article_id=a.id, story_cluster_id=1) for a in reports])
    session.commit()
    before = [(a.id, a.source_domain, a.is_near_duplicate) for a in reports]
    with TestClient(create_app()) as client:
        response = client.get("/stories/1/source-arrivals")
        assert response.status_code == 200
        body = response.json()
        assert body["story_id"] == 1
        assert [s["source_domain"] for s in body["sources"]] == [
            "alpha.example",
            "beta.example",
            "gamma.example",
        ]
        assert body["sources"][0]["first_article_id"] == 1
        assert body["sources"][0]["first_article_url"] == reports[0].url
        assert body["sources"][0]["first_published_at"] == "2026-08-18T00:00:00Z"
        assert body["sources"][2]["first_published_at"] is None
        assert body["days"] == [
            {"day": "2026-08-18", "new_domain_count": 1, "cumulative_domain_count": 1},
            {"day": "2026-08-19", "new_domain_count": 1, "cumulative_domain_count": 2},
            {"day": "2026-08-20", "new_domain_count": 0, "cumulative_domain_count": 2},
        ]
        bundle = load_story(session, 1)
        expected = asdict(build_source_arrivals(bundle))
        for key in [
            "excluded_duplicate_count",
            "unknown_domain_report_count",
            "undated_only_domain_count",
            "note",
        ]:
            assert body[key] == expected[key]
        assert "original reporting" in body["note"]
        assert client.get("/stories/999/source-arrivals").status_code == 404
    session.expire_all()
    assert [
        (a.id, a.source_domain, a.is_near_duplicate)
        for a in session.scalars(select(Article).order_by(Article.id))
    ] == before
    assert len(list(session.scalars(select(ClusterMembership)))) == len(reports)


def test_source_arrivals_empty_story_is_a_valid_empty_view(session: Session) -> None:
    session.add(StoryCluster(id=1, display_title="Empty"))
    session.commit()
    with TestClient(create_app()) as client:
        response = client.get("/stories/1/source-arrivals")
        assert response.status_code == 200
        body = response.json()
        assert body["sources"] == body["days"] == []
        assert body["undated_only_domain_count"] == 0
