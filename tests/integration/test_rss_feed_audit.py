"""Saved RSS coverage through the real adapter, pipeline, API and CLI."""

import httpx
import pytest
from sqlalchemy.orm import Session

from newstrace.config import TopicConfig
from newstrace.ingestion.pipeline import IngestOptions, run_ingestion


def configure_feeds(monkeypatch, responses):
    topics = {"news": TopicConfig(key="news", feeds=list(responses))}
    monkeypatch.setattr("newstrace.ingestion.pipeline.load_topics", lambda: topics)

    def get_text(self, url, **kwargs):
        value = responses[url]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr("newstrace.ingestion.rss.HttpFetcher.get_text", get_text)


def test_all_rss_failures_are_not_a_successful_empty_run(session: Session, monkeypatch) -> None:
    configure_feeds(monkeypatch, {"https://down.example/rss": httpx.ReadTimeout("down")})
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    assert run.status == "failed"
    assert run.failure_count == result.failures == 1
    assert result.fetched == 0


def test_partial_rss_failures_survive_audit_reload(session: Session, monkeypatch) -> None:
    configure_feeds(
        monkeypatch,
        {
            "https://down.example/rss": httpx.ReadTimeout("down"),
            "https://empty.example/rss": '<rss version="2.0"><channel><title>Empty</title></channel></rss>',
        },
    )
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    assert run.status == "completed_with_errors"
    assert run.failure_count == result.failures == 1
    session.expire_all()
    assert run.config["rss_feed_audit"]["coverage_status"] == "partial"


@pytest.mark.parametrize(
    ("payload", "expected_status", "failures", "coverage", "fetched"),
    [
        ("empty", "completed", 0, "complete", 0),
        ("garbage", "failed", 1, "failed", 0),
        ("warning", "completed_with_errors", 0, "partial", 1),
        ("good", "completed", 0, "complete", 1),
    ],
)
def test_saved_outcomes_and_articles(
    session, monkeypatch, payload, expected_status, failures, coverage, fetched
):
    from newstrace.models import Article
    from tests.unit.test_rss_feed_audit import EMPTY, GOOD, WARNING

    text = {"empty": EMPTY, "garbage": "not xml", "warning": WARNING, "good": GOOD}[payload]
    configure_feeds(monkeypatch, {"https://feed.example/rss": text})
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    session.expire_all()
    assert run.status == expected_status
    assert run.failure_count == result.failures == failures
    assert result.fetched == fetched
    assert session.query(Article).count() == fetched
    assert run.config["rss_feed_audit"]["coverage_status"] == coverage
    assert run.config["rss_feed_audit"]["returned_article_count"] == fetched
    assert run.finished_at is not None


def test_no_configured_feeds_is_visible(session, monkeypatch):
    configure_feeds(monkeypatch, {})
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    assert run.status == "completed_with_errors"
    assert result.failures == 0
    assert run.config["rss_feed_audit"]["coverage_status"] == "not_configured"
    assert "no feeds configured" in result.errors[0]


def test_rss_with_supplied_raw_articles_has_no_fetch_audit(session):
    from newstrace.api.serializers import run_to_schema
    from newstrace.ingestion.pipeline import run_summary

    run, _ = run_ingestion(session, IngestOptions(source="rss", index=False), raw_articles=[])
    assert run.status == "completed"
    assert run_to_schema(run).rss_feed_audit is None
    assert run_summary(run)["rss_feed_audit"] is None


def test_saved_audit_api_list_detail_health_and_post(session, monkeypatch):
    from fastapi.testclient import TestClient

    from newstrace.api.app import create_app
    from newstrace.ingestion.pipeline import run_summary

    configure_feeds(monkeypatch, {"https://feed.example/rss": httpx.ReadTimeout("private error")})
    with TestClient(create_app()) as client:
        response = client.post("/ingestion/runs", json={"source": "rss", "index": False})
        assert response.status_code == 201
        body = response.json()
        audit = body["rss_feed_audit"]
        assert audit["failed_feed_count"] == 1
        assert body["status"] == "failed"
        assert client.get(f"/ingestion/runs/{body['id']}").json()["rss_feed_audit"] == audit
        assert client.get("/ingestion/runs").json()[0]["rss_feed_audit"] == audit
        health = client.get("/health").json()
        assert health["status"] == "ok"  # service liveness remains separate from feed coverage
        assert health["last_ingestion_run"]["rss_feed_audit"] == audit
        from newstrace.models import IngestionRun

        assert run_summary(session.get(IngestionRun, body["id"]))["rss_feed_audit"] == audit
        assert "private error" not in str(body)


def test_cli_reports_partial_coverage(session, monkeypatch):
    from typer.testing import CliRunner

    from newstrace.cli import app
    from tests.unit.test_rss_feed_audit import EMPTY

    configure_feeds(
        monkeypatch,
        {
            "https://bad.example/rss": httpx.ReadTimeout("private error"),
            "https://good.example/rss": EMPTY,
        },
    )
    result = CliRunner().invoke(app, ["ingest", "--source", "rss", "--no-index"])
    assert result.exit_code == 0  # preserve CLI exit contract; status/counters carry failure
    assert "status=completed_with_errors" in result.output
    assert "RSS coverage=partial" in result.output
    assert "attempted=2/2" in result.output
    assert "private error" not in result.output


def test_attempts_for_different_topics_are_saved_separately(session, monkeypatch):
    from newstrace.models import Article
    from tests.unit.test_rss_feed_audit import GOOD

    configure_feeds(monkeypatch, {"https://feed.example/rss": GOOD})
    monkeypatch.setattr(
        "newstrace.ingestion.pipeline.load_topics",
        lambda: {
            "first": TopicConfig(key="first", feeds=["https://feed.example/rss"]),
            "second": TopicConfig(key="second", feeds=["https://feed.example/rss"]),
        },
    )
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    audit = run.config["rss_feed_audit"]
    assert audit["configured_feed_count"] == audit["attempted_feed_count"] == 2
    assert [row["topic"] for row in audit["outcomes"]] == ["first", "second"]
    assert audit["returned_article_count"] == result.fetched == 2
    assert session.query(Article).count() == 1  # article accounting stays idempotent


def test_real_http_failure_and_success_are_audited_and_indexed(session, monkeypatch):
    import respx

    from newstrace.models import ClusterMembership, EmbeddingRecord, IngestionRun, StoryCluster
    from tests.unit.test_rss_feed_audit import GOOD

    monkeypatch.setattr(
        "newstrace.ingestion.pipeline.load_topics",
        lambda: {
            "news": TopicConfig(
                key="news", feeds=["https://down.example/rss", "https://up.example/rss"]
            ),
        },
    )
    monkeypatch.setenv("NEWSTRACE_HTTP_MAX_RETRIES", "1")
    with respx.mock:
        down = respx.get("https://down.example/rss").mock(return_value=httpx.Response(403))
        up = respx.get("https://up.example/rss").mock(return_value=httpx.Response(200, text=GOOD))
        run, result = run_ingestion(session, IngestOptions(source="rss", index=True))
    assert down.call_count == up.call_count == 1
    assert run.status == "completed_with_errors"
    assert result.fetched == result.inserted == result.failures == 1
    assert session.query(EmbeddingRecord).count() == session.query(StoryCluster).count() == 1
    assert session.query(ClusterMembership).count() == 1
    session.expire_all()
    saved = session.get(IngestionRun, run.id).config["rss_feed_audit"]
    assert saved["outcomes"][0]["http_status"] == 403
    assert saved["outcomes"][1]["status"] == "parsed"


def test_feed_and_article_failures_are_both_counted(session, monkeypatch):
    from newstrace.ingestion.base import IngestionResult
    from tests.unit.test_rss_feed_audit import GOOD

    configure_feeds(
        monkeypatch,
        {"https://bad.example/rss": httpx.ReadTimeout("down"), "https://up.example/rss": GOOD},
    )
    monkeypatch.setattr(
        "newstrace.ingestion.pipeline.persist_articles",
        lambda *a, **k: IngestionResult(fetched=1, failures=2, errors=["article failures"]),
    )
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    assert run.failure_count == result.failures == 3
    assert run.config["rss_feed_audit"]["failed_feed_count"] == 1
    assert run.errors["messages"][0] == "article failures"


def test_selected_topic_limits_saved_attempt_population(session, monkeypatch):
    from tests.unit.test_rss_feed_audit import EMPTY

    configure_feeds(monkeypatch, {"https://selected.example/rss": EMPTY})
    monkeypatch.setattr(
        "newstrace.ingestion.pipeline.load_topics",
        lambda: {
            "news": TopicConfig(key="news", feeds=["https://selected.example/rss"]),
            "other": TopicConfig(key="other", feeds=["https://must-not-fetch.example/rss"]),
        },
    )
    run, _ = run_ingestion(session, IngestOptions(source="rss", topic="news", index=False))
    audit = run.config["rss_feed_audit"]
    assert audit["attempted_feed_count"] == audit["configured_feed_count"] == 1
    assert audit["outcomes"][0]["topic"] == "news"


def test_unexpected_collection_error_keeps_partial_attempt_audit(session, monkeypatch):
    from newstrace.ingestion.rss import RssAdapter
    from tests.unit.test_rss_feed_audit import EMPTY

    configure_feeds(monkeypatch, {"https://feed.example/rss": EMPTY})
    real_fetch = RssAdapter.fetch

    def abort(self, **kwargs):
        real_fetch(self, **kwargs)
        raise RuntimeError("collection aborted")

    monkeypatch.setattr(RssAdapter, "fetch", abort)
    run, result = run_ingestion(session, IngestOptions(source="rss", index=False))
    assert run.status == "failed"
    assert result.failures == 1
    assert run.config["rss_feed_audit"]["coverage_status"] == "incomplete"
    assert run.config["rss_feed_audit"]["outcomes"][0]["status"] == "empty"
