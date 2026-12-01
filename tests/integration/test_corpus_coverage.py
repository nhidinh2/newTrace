"""Coverage describes stored reports, not source independence or factual accuracy."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

from newstrace.coverage import corpus_coverage
from newstrace.models import Article, ClusterMembership, StoryCluster
from tests.conftest import BASE_TIME


def test_coverage_endpoint_exposes_the_whole_population(api_client: TestClient) -> None:
    response = api_client.get("/health/coverage?limit=1")
    assert response.status_code == 200
    body = response.json()
    assert body["totals"]["article_count"] == 4
    assert body["totals"]["duplicate_count"] == 1
    assert body["totals"]["non_duplicate_count"] == 3
    assert body["totals"]["dated_count"] == 4
    assert body["totals"]["clustered_count"] == 4
    assert body["totals"]["known_domain_count"] == 4
    assert body["source_group_count"] == 4
    assert len(body["sources"]) == 1
    assert body["limit"] == 1
    assert body["offset"] == 0
    assert "independence" in body["note"]


def add_reports(session: Session, domains: list[str]) -> list[Article]:
    reports = [
        Article(
            url=f"https://fixture.example/{i}",
            canonical_url=f"https://fixture.example/{i}",
            title=f"Report {i}",
            source_domain=domain,
            normalized_text_hash=f"text-{i}",
            normalized_title_hash=f"title-{i}",
            published_at=BASE_TIME if i % 2 == 0 else None,
            retrieved_at=BASE_TIME,
            is_near_duplicate=i % 3 == 0,
        )
        for i, domain in enumerate(domains)
    ]
    session.add_all(reports)
    session.commit()
    return reports


def test_missing_metadata_and_multiple_memberships_count_once(session: Session) -> None:
    reports = add_reports(session, [" Alpha.Example ", "alpha.example", "", "  ", "beta.example"])
    stories = [StoryCluster(display_title=f"Story {i}") for i in range(2)]
    session.add_all(stories)
    session.flush()
    session.add_all(
        [
            ClusterMembership(article_id=reports[0].id, story_cluster_id=story.id)
            for story in stories
        ]
    )
    session.add(ClusterMembership(article_id=reports[2].id, story_cluster_id=stories[0].id))
    session.commit()
    session.expunge_all()
    result = corpus_coverage(session)
    assert result.totals.model_dump() == {
        "article_count": 5,
        "duplicate_count": 2,
        "non_duplicate_count": 3,
        "dated_count": 3,
        "undated_count": 2,
        "clustered_count": 2,
        "unclustered_count": 3,
        "known_domain_count": 2,
        "unknown_domain_article_count": 2,
    }
    assert result.source_group_count == 3
    assert [s.source_domain for s in result.sources] == ["alpha.example", None, "beta.example"]
    alpha, unknown, beta = result.sources
    assert (alpha.clustered_count, alpha.undated_count, alpha.duplicate_count) == (1, 1, 1)
    assert (unknown.clustered_count, unknown.undated_count, unknown.duplicate_count) == (1, 1, 1)
    assert beta.article_count == 1
    for name in (
        "article_count",
        "duplicate_count",
        "dated_count",
        "undated_count",
        "clustered_count",
        "unclustered_count",
    ):
        assert sum(getattr(row, name) for row in result.sources) == getattr(result.totals, name)
    # No article entities or relationships were hydrated for the audit.
    assert not session.identity_map


@pytest.mark.parametrize("count", [0, 1, 1201])
def test_bounded_aggregate_reads_and_deterministic_pages(session: Session, count: int) -> None:
    add_reports(session, [f"source{i:04}.example" for i in range(count)])
    session.expunge_all()
    statements = []

    def capture(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    engine = session.get_bind()
    event.listen(engine, "before_cursor_execute", capture)
    try:
        result = corpus_coverage(session, limit=25, offset=25)
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert len(statements) == 2
    assert all(sql.lstrip().upper().startswith("SELECT") for sql in statements)
    assert not session.identity_map
    assert result.totals.article_count == count
    assert result.source_group_count == count
    assert len(result.sources) == min(25, max(0, count - 25))
    assert [s.source_domain for s in result.sources] == [
        f"source{i:04}.example" for i in range(25, min(50, count))
    ]
    if count == 0:
        assert set(result.totals.model_dump().values()) == {0}
    else:
        assert result.totals.clustered_count == 0
        assert result.totals.unclustered_count == count


def test_only_unknown_domains_still_form_one_group(session: Session) -> None:
    add_reports(session, ["", " ", "   "])
    result = corpus_coverage(session)
    assert result.source_group_count == 1
    assert result.totals.known_domain_count == 0
    assert result.totals.unknown_domain_article_count == 3
    assert result.sources[0].source_domain is None
    assert result.sources[0].article_count == 3


@pytest.mark.parametrize(
    "params", ["limit=0", "limit=201", "offset=-1", "offset=9223372036854775808"]
)
def test_coverage_api_rejects_unbounded_pages(api_client: TestClient, params: str) -> None:
    assert api_client.get(f"/health/coverage?{params}").status_code == 422


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limit": True},
        {"limit": 0},
        {"limit": 201},
        {"offset": -1},
        {"offset": 2**63},
        {"offset": 1.5},
    ],
)
def test_service_rejects_invalid_pages(session: Session, kwargs: dict) -> None:
    with pytest.raises(ValueError):
        corpus_coverage(session, **kwargs)


def test_api_pages_preserve_totals_and_do_not_initialize_models(
    api_client: TestClient, monkeypatch
) -> None:
    from newstrace.api.routes import health

    def fail(*_args, **_kwargs):
        raise AssertionError("Coverage must not load an embedding model")

    monkeypatch.setattr(health, "get_embedder", fail)
    bodies = [
        api_client.get(f"/health/coverage?limit=2&offset={offset}").json() for offset in (0, 2, 200)
    ]
    assert all(b["totals"] == bodies[0]["totals"] for b in bodies)
    assert [row["source_domain"] for b in bodies[:2] for row in b["sources"]] == [
        "alpha.example",
        "beta.example",
        "gamma.example",
        "wire.example",
    ]
    assert bodies[2]["sources"] == []
