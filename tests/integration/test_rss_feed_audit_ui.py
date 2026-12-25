"""Exercise saved feed diagnostics through the actual Health page."""

import httpx

from newstrace.ingestion.pipeline import IngestOptions, run_ingestion
from newstrace.models import IngestionRun
from tests.integration.test_corpus_coverage_ui import health_app
from tests.integration.test_rss_feed_audit import configure_feeds
from tests.unit.test_rss_feed_audit import EMPTY, WARNING


def test_health_exposes_partial_feed_coverage(session, monkeypatch):
    configure_feeds(
        monkeypatch,
        {
            "https://private.example/token": httpx.ReadTimeout("private failure"),
            "https://good.example/rss": EMPTY,
        },
    )
    run, _ = run_ingestion(session, IngestOptions(source="rss", index=False))
    app = health_app()
    assert not app.exception
    assert any("RSS coverage: partial" in item.value for item in app.warning)
    frame = next(item.value for item in app.dataframe if "Outcome" in item.value.columns)
    assert frame["Outcome"].tolist() == ["fetch_failed", "empty"]
    assert frame["Feed #"].tolist() == [1, 2]
    assert len(app.get("download_button")) == 1
    assert app.selectbox(key="rss_coverage_run").value == run.id
    assert "private.example" not in str(frame)


def test_health_distinguishes_complete_empty_historical_and_zero_config(session, monkeypatch):
    configure_feeds(monkeypatch, {})
    empty_config, _ = run_ingestion(session, IngestOptions(source="rss", index=False))
    historical = IngestionRun(source="rss", status="completed", config={})
    session.add(historical)
    session.commit()
    configure_feeds(monkeypatch, {"https://empty.example/rss": EMPTY})
    measured, _ = run_ingestion(session, IngestOptions(source="rss", index=False))
    app = health_app()
    assert not app.exception
    assert any("RSS coverage: complete" in item.value for item in app.success)
    assert app.selectbox(key="rss_coverage_run").value == measured.id
    app.selectbox(key="rss_coverage_run").select(historical.id).run()
    assert not app.exception
    assert any("Feed coverage unavailable" in item.value for item in app.info)
    app.selectbox(key="rss_coverage_run").select(empty_config.id).run()
    assert any("RSS coverage: not_configured" in item.value for item in app.warning)


def test_health_keeps_salvaged_articles_and_resets_deleted_selection(session, monkeypatch):
    configure_feeds(monkeypatch, {"https://feed.example/rss": WARNING})
    older, _ = run_ingestion(session, IngestOptions(source="rss", index=False))
    newer, _ = run_ingestion(session, IngestOptions(source="rss", index=False))
    app = health_app()
    assert not app.exception
    assert any("RSS coverage: partial" in item.value for item in app.warning)
    frame = next(item.value for item in app.dataframe if "Outcome" in item.value.columns)
    assert frame["Articles returned"].tolist() == [1]
    session.delete(newer)
    session.commit()
    app.run()
    assert not app.exception
    assert app.selectbox(key="rss_coverage_run").value == older.id
