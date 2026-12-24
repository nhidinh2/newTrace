"""Retry-After behavior through real GDELT fetching, persistence and run audits."""

from pathlib import Path

import httpx
import pytest
import respx
from sqlalchemy.orm import Session

from newstrace.ingestion.gdelt import GDELT_DOC_ENDPOINT
from newstrace.ingestion.pipeline import IngestOptions, run_ingestion
from newstrace.models import IngestionRun
from tests.unit.test_retry_after import Clock, fetcher_for


@respx.mock
@pytest.mark.parametrize("wait", ["17", "Thu, 24 Dec 2026 15:00:17 GMT"])
def test_throttled_ingestion_eventually_persists_articles(
    session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wait: str
) -> None:
    clock = Clock()
    body = (Path(__file__).parents[1] / "fixtures" / "gdelt_sample.json").read_text()
    route = respx.get(GDELT_DOC_ENDPOINT).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": wait}),
            httpx.Response(200, text=body),
        ]
    )
    fetcher = fetcher_for(tmp_path / "responses", clock)
    monkeypatch.setattr("newstrace.ingestion.gdelt.HttpFetcher", lambda: fetcher)
    run, result = run_ingestion(
        session, IngestOptions(source="gdelt", topic="ai_models", index=False)
    )
    assert run.status == "completed"
    assert result.fetched == 4
    assert result.inserted > 0
    assert result.failures == 0
    assert clock.sleeps == [17]
    assert route.call_count == 2
    session.expire_all()
    assert session.get(IngestionRun, run.id).inserted_count == result.inserted


@respx.mock
def test_excessive_delay_is_saved_as_a_fetch_failure(
    session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    route = respx.get(GDELT_DOC_ENDPOINT).mock(
        return_value=httpx.Response(503, headers={"Retry-After": "120"})
    )
    fetcher = fetcher_for(tmp_path / "responses", clock)
    monkeypatch.setattr("newstrace.ingestion.gdelt.HttpFetcher", lambda: fetcher)
    run, result = run_ingestion(
        session, IngestOptions(source="gdelt", topic="ai_models", index=False)
    )
    assert run.status == "failed"
    assert result.failures == 1
    assert result.fetched == result.inserted == 0
    assert "http_retry_after_max_wait_seconds=60" in run.errors["fetch"]
    assert route.call_count == 1
    assert clock.sleeps == []
    session.expire_all()
    saved = session.get(IngestionRun, run.id)
    assert saved.status == "failed"
    assert saved.failure_count == 1
    assert saved.finished_at is not None
