"""Portable, read-only story evidence dossiers."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from newstrace.dossier import StoryDossier, build_dossier, dossier_json, dossier_markdown
from newstrace.models import Article, Base, Claim, ClaimEvidence, ClusterMembership, StoryCluster
from newstrace.stories import load_story


def test_dossier_download_contract(api_client):
    story = api_client.get("/stories").json()[0]
    response = api_client.get(f"/stories/{story['id']}/export")
    assert response.status_code == 200
    assert (
        response.headers["content-disposition"] == f"attachment; filename=story-{story['id']}.json"
    )
    data = response.json()
    assert data["schema_version"] == "newstrace.story-dossier.v1"
    assert data["story"]["id"] == story["id"]
    assert data["articles"]
    assert "not a fact checker" in " ".join(data["notes"])
    markdown = api_client.get(f"/stories/{story['id']}/export?format=markdown")
    assert markdown.status_code == 200
    assert markdown.headers["content-type"].startswith("text/markdown")
    assert "Stored claims and evidence" in markdown.text
    assert api_client.get("/stories/999999/export").status_code == 404
    assert api_client.get(f"/stories/{story['id']}/export?format=pdf").status_code == 422


NOW = datetime(2026, 12, 12, 15, tzinfo=UTC)


def report(identifier, *, domain="news.example", published=NOW, copy=False):
    return Article(
        id=identifier,
        title=f"Report {identifier} café",
        url=f"https://{domain or 'unknown.example'}/{identifier}",
        canonical_url=f"https://unique.example/{identifier}",
        source_domain=domain,
        description="Stored article excerpt. No full text is implied.",
        normalized_text_hash=f"text-{identifier}",
        normalized_title_hash=f"title-{identifier}",
        published_at=published,
        retrieved_at=NOW,
        is_near_duplicate=copy,
    )


def seed(session, count=3):
    # Deliberately stale counters must not define the exported population.
    session.add(
        StoryCluster(
            id=1, display_title="Evidence dossier", article_count=9000, distinct_domain_count=8000
        )
    )
    session.add(StoryCluster(id=2, display_title="Unrelated", article_count=1))
    articles = [report(i) for i in range(1, count + 1)]
    session.add_all(articles)
    session.flush()
    session.add_all([ClusterMembership(story_cluster_id=1, article_id=a.id) for a in articles])
    session.commit()
    return articles


def add_claim(session, identifier, *, story=1):
    claim = Claim(
        id=identifier,
        story_cluster_id=story,
        normalized_claim=f"Stored claim {identifier}",
        claim_hash=str(identifier),
        confidence=0.7,
    )
    session.add(claim)
    session.flush()
    return claim


def add_evidence(session, claim, article, *, identifier=None, stance="reports"):
    evidence = ClaimEvidence(
        id=identifier,
        claim_id=claim,
        article_id=article,
        excerpt="Exact stored passage.\nSecond line: 71.4 percent.",
        excerpt_start=12,
        excerpt_end=61,
        stance=stance,
        confidence=0.6,
    )
    session.add(evidence)
    session.flush()
    return evidence


def export(session):
    return build_dossier(session, load_story(session, 1), exported_at=NOW)


def test_complete_inventory_counts_dates_copies_and_external_evidence(session):
    articles = seed(session)
    articles[0].published_at = NOW.replace(tzinfo=None)
    articles[1].published_at = NOW.astimezone(timezone(timedelta(hours=-6)))
    articles[1].source_domain = "wire.example"
    articles[1].is_near_duplicate = True
    articles[1].duplicate_of_article_id = 1
    articles[1].duplicate_reason = "exact_text"
    articles[1].duplicate_similarity = 1.0
    articles[2].source_domain = ""
    articles[2].published_at = None
    session.add(report(10, domain="outside.example"))
    add_claim(session, 2)
    add_claim(session, 1)
    add_claim(session, 3, story=2)
    add_evidence(session, 1, 1, identifier=2, stance="supports")
    add_evidence(session, 1, 2, identifier=1, stance="disputes")
    add_evidence(session, 1, 10, identifier=3, stance="unclear")
    add_evidence(session, 3, 1, identifier=4)
    session.commit()
    session.expunge_all()
    data = export(session)
    assert data.story.article_count == 3
    assert data.story.non_copy_article_count == 2
    assert data.story.marked_copy_count == 1
    assert data.story.distinct_non_copy_domains == ["news.example"]
    assert data.story.undated_article_count == 1
    assert [a.id for a in data.articles] == [1, 2, 3, 10]
    assert [a.in_story for a in data.articles] == [True, True, True, False]
    assert data.articles[0].published_at == data.articles[1].published_at == NOW
    assert data.articles[2].published_at is None
    assert data.articles[1].duplicate_of_article_id == 1
    assert data.articles[1].duplicate_reason == "exact_text"
    assert [c.id for c in data.claims] == [1, 2]
    assert data.claims[1].evidence == []
    assert [e.id for e in data.claims[0].evidence] == [1, 2, 3]
    assert data.claims[0].evidence[-1].source_status == "outside_story"
    assert data.claims[0].evidence[0].excerpt == "Exact stored passage.\nSecond line: 71.4 percent."
    assert data.claims[0].evidence[0].excerpt_start == 12
    markdown = dossier_markdown(data)
    assert "outside story; evidence reference only" in markdown
    assert "marked copy" in markdown
    assert "No stored evidence rows for this claim" in markdown
    assert "stored stance: disputes" in markdown
    assert StoryDossier.model_validate_json(dossier_json(data)) == data
    assert "café" in dossier_json(data)


@pytest.mark.parametrize("count", [0, 1, 40, 1201])
def test_cold_export_has_four_selects_and_no_claim_or_article_cap(session, count):
    seed(session, max(1, count))
    for i in range(count):
        add_claim(session, i + 1)
        add_evidence(session, i + 1, i + 1)
    session.commit()
    queries = []

    def record(conn, cursor, statement, parameters, context, executemany):
        queries.append((statement, parameters))

    with Session(session.get_bind()) as cold:
        event.listen(session.get_bind(), "before_cursor_execute", record)
        try:
            data = export(cold)
            dossier_json(data)
            dossier_markdown(data)
        finally:
            event.remove(session.get_bind(), "before_cursor_execute", record)
    assert len(queries) == 4
    assert all(sql.lstrip().upper().startswith("SELECT") for sql, _ in queries)
    assert all(len(params) == 1 for _, params in queries)
    assert len(data.claims) == count
    assert len(data.articles) == max(1, count)
    assert sum(len(c.evidence) for c in data.claims) == count


def test_missing_historical_article_is_not_silently_dropped(session):
    seed(session)
    add_claim(session, 1)
    session.commit()
    # Simulate a legacy database written without SQLite FK enforcement.
    raw = session.get_bind().raw_connection()
    try:
        raw.execute("PRAGMA foreign_keys=OFF")
        raw.execute(
            "INSERT INTO claim_evidence (id, claim_id, article_id, excerpt, excerpt_start, excerpt_end, stance, confidence, created_at) VALUES (1, 1, 999, 'Orphan passage', 0, 14, 'reports', 0.4, '2026-12-12')"
        )
        raw.commit()
        raw.execute("PRAGMA foreign_keys=ON")
    finally:
        raw.close()
    data = export(session)
    assert data.claims[0].evidence[0].source_status == "missing_article"
    assert data.claims[0].evidence[0].article_id == 999
    assert "Missing article" in dossier_markdown(data)
    assert "Source link unavailable" in dossier_markdown(data)
    assert len(data.articles) == 3


def test_deleted_article_cascades_evidence_without_fabricating_passages(session):
    seed(session)
    add_claim(session, 1)
    add_evidence(session, 1, 1)
    session.commit()
    from sqlalchemy import delete

    session.execute(delete(Article).where(Article.id == 1))
    session.commit()
    data = export(session)
    assert data.story.article_count == 2
    assert data.claims[0].evidence == []


def test_empty_story_and_copy_only_story(session):
    seed(session, 0)
    data = export(session)
    assert data.story.article_count == 0
    assert data.articles == data.claims == []
    assert "No reports in this story" in dossier_markdown(data)
    assert "No stored claims" in dossier_markdown(data)
    session.add(report(1, copy=True))
    session.flush()
    session.add(ClusterMembership(story_cluster_id=1, article_id=1))
    session.commit()
    data = export(session)
    assert data.story.marked_copy_count == 1
    assert data.story.distinct_non_copy_domains == []
    assert data.story.non_copy_article_count == 0


def database_state(session):
    return {
        table.name: list(session.execute(select(table)).mappings())
        for table in Base.metadata.sorted_tables
    }


def test_api_export_is_read_only_model_free_and_serializers_agree(session, monkeypatch):
    seed(session)
    add_claim(session, 1)
    add_evidence(session, 1, 1)
    session.commit()
    before = database_state(session)
    import httpx

    from newstrace.representations import embedder
    from newstrace.summarization.extractive import ExtractiveSummarizer

    def forbidden(*args, **kwargs):
        raise AssertionError("Export must use recorded data only")

    monkeypatch.setattr(embedder, "get_embedder", forbidden)
    monkeypatch.setattr(ExtractiveSummarizer, "summarize_bundle", forbidden)
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    # Starlette's TestClient is itself httpx; test the route directly here.
    from newstrace.api.routes.stories import export_story

    response = export_story(1, session, "json")
    payload = StoryDossier.model_validate_json(response.body)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-type"] == "application/json"
    markdown = export_story(1, session, "markdown")
    assert markdown.headers["content-disposition"] == "attachment; filename=story-1.md"
    # Only the capture timestamp may differ across two live reads.
    payload2 = export(session).model_copy(update={"exported_at": payload.exported_at})
    assert payload == payload2
    assert not session.new and not session.dirty and not session.deleted
    assert database_state(session) == before


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "//evil.example/report",
        "file:///tmp/a",
        "https://[invalid",
        "https://safe.example/\nattack",
    ],
)
def test_markdown_does_not_link_unsafe_source_urls_but_json_preserves_them(session, url):
    articles = seed(session, 1)
    articles[0].url = url
    session.commit()
    data = export(session)
    assert data.articles[0].url == url
    markdown = dossier_markdown(data)
    assert "Source URL (not linked)" in markdown
    assert "[Open source]" not in markdown


def test_markdown_escapes_stored_html_headings_images_and_link_destinations(session):
    articles = seed(session, 1)
    hostile = "<script>alert(1)</script>\n# forged\n![pixel](https://evil.example/pixel) **claim** `code` | cell"
    session.get(StoryCluster, 1).display_title = hostile
    articles[0].title = hostile
    articles[0].description = hostile
    articles[0].url = 'https://safe.example/a(b)>[x]?q="word"'
    claim = add_claim(session, 1)
    claim.normalized_claim = hostile
    ev = add_evidence(session, 1, 1)
    ev.excerpt = hostile
    session.commit()
    data = export(session)
    markdown = dossier_markdown(data)
    assert "<script>" not in markdown
    assert "\n# forged" not in markdown
    assert "![pixel]" not in markdown
    assert "**claim**" not in markdown
    assert "&lt;script&gt;" in markdown
    assert r"\!\[pixel\]\(https://evil\.example/pixel\)" in markdown
    assert "[Open source](<https://safe.example/a%28b%29%3E%5Bx%5D?q=%22word%22>)" in markdown
    assert (
        StoryDossier.model_validate_json(dossier_json(data)).claims[0].evidence[0].excerpt
        == hostile
    )


def test_same_capture_time_is_deterministic_across_cold_sessions_and_input_permutations(session):
    seed(session)
    add_claim(session, 3)
    add_claim(session, 1)
    add_evidence(session, 3, 3)
    add_evidence(session, 1, 1)
    session.commit()
    first = export(session)
    with Session(session.get_bind()) as cold:
        bundle = load_story(cold, 1)
        bundle.articles.reverse()
        second = build_dossier(cold, bundle, exported_at=NOW)
    assert dossier_json(first) == dossier_json(second)
    assert dossier_markdown(first) == dossier_markdown(second)


def test_each_markdown_evidence_links_its_own_report(session):
    seed(session)
    session.add(report(10, domain="outside.example"))
    add_claim(session, 1)
    for identifier, article_id in enumerate([2, 1, 10, 3], start=1):
        add_evidence(session, 1, article_id, identifier=identifier)
    session.commit()
    data = export(session)
    markdown = dossier_markdown(data).split("## Stored claims and evidence", 1)[1]
    for identifier, article_id in enumerate([2, 1, 10, 3], start=1):
        block = markdown.split(f"- Evidence {identifier} ·", 1)[1].split("- Evidence ", 1)[0]
        domain = "outside.example" if article_id == 10 else "news.example"
        assert f"[Open source](<https://{domain}/{article_id}>)" in block
        assert block.count("[Open source]") == 1
