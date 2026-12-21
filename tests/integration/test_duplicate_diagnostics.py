"""Candidate truncation is measured, reset per check and retained in run audits."""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from newstrace.ingestion.deduplicate import DuplicateDetector
from newstrace.ingestion.normalize import normalize_article
from tests.integration.test_duplicate_candidates import HEADLINE, _raw, _store


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("size", [0, 1, 2, 3, 8])
def test_lookahead_distinguishes_full_budget_from_truncation(
    session: Session, fallback: bool, size: int
) -> None:
    stored = [_store(session, _raw(i, title=f"{HEADLINE} | Daily News")) for i in range(size)]
    detector = DuplicateDetector(
        session, max_candidates=2, title_threshold=0.5 if fallback else 0.9
    )
    ids = detector._candidate_ids(normalize_article(_raw(99)))
    assert ids == [article.id for article in stored[:2]]
    diagnostics = detector.last_diagnostics
    assert diagnostics.strategy == ("window_scan" if fallback else "indexed")
    assert diagnostics.candidates_scored == min(size, 2)
    assert diagnostics.truncated is (size > 2)


def test_exact_match_resets_previous_near_check_diagnostics(session: Session) -> None:
    for i in range(3):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News"))
    detector = DuplicateDetector(session, max_candidates=1)
    assert detector.check(normalize_article(_raw(99))).is_duplicate
    assert detector.last_diagnostics.truncated
    assert detector.last_candidate_count == 1
    assert (
        detector.check(normalize_article(_raw(0, title=f"{HEADLINE} | Daily News"))).reason
        == "canonical_url"
    )
    assert detector.last_candidate_count == 0
    assert detector.last_diagnostics.strategy == "not_run"
    assert detector.last_diagnostics.candidates_scored == 0
    assert not detector.last_diagnostics.truncated


@pytest.mark.parametrize("fallback", [False, True])
def test_excluded_reports_do_not_trigger_truncation(session: Session, fallback: bool) -> None:
    from datetime import timedelta

    from tests.conftest import BASE_TIME

    for i in range(4):
        _store(session, _raw(i, title=f"{HEADLINE} | The Herald"), is_near_duplicate=True)
        _store(
            session,
            _raw(10 + i, title=f"{HEADLINE} | The Herald"),
            published_at=BASE_TIME - timedelta(days=10),
        )
    original = _store(session, _raw(20, title=f"{HEADLINE} | Daily News"))
    detector = DuplicateDetector(
        session, max_candidates=1, title_threshold=0.5 if fallback else 0.9
    )
    verdict = detector.check(normalize_article(_raw(99)))
    assert verdict.duplicate_of_id == original.id
    assert detector.last_diagnostics.candidates_scored == 1
    assert not detector.last_diagnostics.truncated


def test_unkeyed_probe_records_zero_comparisons(session: Session) -> None:
    detector = DuplicateDetector(session)
    assert not detector.check(normalize_article(_raw(99, title="", excerpt=""))).is_duplicate
    assert detector.last_diagnostics.strategy == "indexed"
    assert detector.last_diagnostics.candidates_scored == 0
    assert not detector.last_diagnostics.truncated


@pytest.mark.parametrize("exact", ["text", "title"])
def test_hash_match_also_resets_diagnostics(session: Session, exact: str) -> None:
    _store(session, _raw(0))
    detector = DuplicateDetector(session)
    detector.check(normalize_article(_raw(98, title=f"{HEADLINE} | Daily News")))
    probe = _raw(99, excerpt="changed body" if exact == "title" else _raw(0).excerpt)
    verdict = detector.check(normalize_article(probe))
    assert verdict.reason == ("title_hash" if exact == "title" else "normalized_text_hash")
    assert detector.last_candidate_count == 0
    assert detector.last_diagnostics.strategy == "not_run"


@pytest.mark.parametrize("matched", [False, True])
def test_ingestion_audit_survives_reload_and_exact_reingestion(
    session: Session, monkeypatch: pytest.MonkeyPatch, matched: bool
) -> None:
    from newstrace.config import get_settings
    from newstrace.ingestion.pipeline import IngestOptions, run_ingestion, run_summary
    from newstrace.models import IngestionRun

    for i in range(3):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News", excerpt=""))
    session.commit()
    if not matched:
        monkeypatch.setattr("newstrace.ingestion.deduplicate.title_similarity", lambda *_: 0)
    settings = get_settings().model_copy(update={"near_duplicate_max_candidates": 1})
    run, result = run_ingestion(
        session,
        IngestOptions(index=False),
        settings=settings,
        raw_articles=[
            _raw(99),
            _raw(99),
            _raw(100, title="invalid").model_copy(update={"url": ""}),
        ],
    )
    expected = {
        "checked_articles": 2,
        "exact_matches": 1,
        "near_checks": 1,
        "window_scan_checks": 0,
        "candidates_scored": 1,
        "truncated_checks": 1,
        "truncated_unmatched_checks": int(not matched),
        "truncated_unmatched_urls": [] if matched else ["https://publisher99.example/report"],
    }
    assert result.duplicate_detection.as_dict() == expected
    assert result.as_dict()["duplicate_detection"] == expected
    assert result.skipped == 2
    assert result.duplicates == int(matched)
    assert result.inserted == int(not matched)
    run_id = run.id
    session.expunge_all()
    stored = session.get(IngestionRun, run_id)
    assert stored is not None
    assert stored.status == "completed"
    audit = stored.config["duplicate_detection"]
    assert audit == {
        "title_threshold": 0.9,
        "excerpt_threshold": 0.92,
        "window_hours": 96,
        "max_candidates": 1,
        "diagnostics": expected,
    }
    assert run_summary(stored)["duplicate_detection"] == audit


def test_empty_completed_run_and_fetch_failure_have_distinct_audits(session: Session) -> None:
    from newstrace.ingestion.pipeline import IngestOptions, run_ingestion

    completed, _ = run_ingestion(session, IngestOptions(index=False), raw_articles=[])
    assert completed.config["duplicate_detection"]["diagnostics"]["checked_articles"] == 0
    failed, _ = run_ingestion(session, IngestOptions(source="unknown", index=False))
    assert failed.status == "failed"
    assert failed.config["duplicate_detection"]["diagnostics"] is None


def test_result_merging_retains_all_diagnostic_counters() -> None:
    from newstrace.ingestion.base import IngestionResult
    from newstrace.ingestion.diagnostics import CandidateDiagnostics

    left, right = IngestionResult(), IngestionResult()
    left.duplicate_detection.record(CandidateDiagnostics(), is_duplicate=True)
    right.duplicate_detection.record(
        CandidateDiagnostics("window_scan", 7, True), is_duplicate=False
    )
    left.merge(right)
    assert left.duplicate_detection.as_dict() == {
        "checked_articles": 2,
        "exact_matches": 1,
        "near_checks": 1,
        "window_scan_checks": 1,
        "candidates_scored": 7,
        "truncated_checks": 1,
        "truncated_unmatched_checks": 1,
        "truncated_unmatched_urls": [],
    }
    assert right.duplicate_detection.checked_articles == 1


def test_api_exposes_saved_and_historical_audits(session: Session) -> None:
    from fastapi.testclient import TestClient

    from newstrace.api.app import create_app
    from newstrace.models import IngestionRun

    historical = IngestionRun(source="fixtures", status="completed", config={})
    session.add(historical)
    session.commit()
    with TestClient(create_app()) as client:
        assert client.get(f"/ingestion/runs/{historical.id}").json()["duplicate_detection"] is None
        assert client.get("/health").json()["last_ingestion_run"]["duplicate_detection"] is None
        created = client.post("/ingestion/runs", json={"source": "fixtures", "index": False})
        assert created.status_code == 201
        run = created.json()
        audit = run["duplicate_detection"]
        stats = audit["diagnostics"]
        assert stats["checked_articles"] == run["fetched_count"]
        assert stats["checked_articles"] == stats["exact_matches"] + stats["near_checks"]
        assert client.get(f"/ingestion/runs/{run['id']}").json()["duplicate_detection"] == audit
        assert client.get("/ingestion/runs").json()[0]["duplicate_detection"] == audit
        assert client.get("/health").json()["last_ingestion_run"]["duplicate_detection"] == audit
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        assert "DuplicateDetectionAudit" in schema


def test_cli_reports_truncation(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    from newstrace.cli import app

    for i in range(3):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News", excerpt=""))
    session.commit()
    monkeypatch.setenv("NEWSTRACE_NEAR_DUPLICATE_MAX_CANDIDATES", "1")
    from newstrace.config import reset_caches

    reset_caches()
    monkeypatch.setattr("newstrace.ingestion.pipeline.collect_raw_articles", lambda *_: [_raw(99)])
    result = CliRunner().invoke(app, ["ingest", "--source", "fixtures", "--no-index"])
    assert result.exit_code == 0, result.output
    assert "truncated_checks=1" in result.output
    assert "truncated_unmatched_checks=0" in result.output
    assert "Candidate budget omitted eligible reports" in result.output


def test_audit_counts_completed_checks_before_storage_failure(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    from newstrace.config import get_settings
    from newstrace.ingestion.pipeline import IngestOptions, run_ingestion

    for i in range(3):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News", excerpt=""))
    session.commit()

    def fail_index(*_):
        raise SQLAlchemyError("synthetic storage failure")

    monkeypatch.setattr("newstrace.ingestion.pipeline.index_article", fail_index)
    settings = get_settings().model_copy(update={"near_duplicate_max_candidates": 1})
    run, result = run_ingestion(
        session,
        IngestOptions(index=False),
        settings=settings,
        raw_articles=[_raw(99), _raw(0, title=f"{HEADLINE} | Daily News", excerpt="")],
    )
    assert run.status == "completed_with_errors"
    assert result.failures == 1
    assert result.duplicates == result.inserted == 0
    assert result.skipped == 1
    stats = run.config["duplicate_detection"]["diagnostics"]
    assert stats["checked_articles"] == 2
    assert stats["exact_matches"] == 1
    assert stats["near_checks"] == stats["truncated_checks"] == 1


def test_failed_detector_query_is_excluded_from_completed_checks(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import SQLAlchemyError

    from newstrace.ingestion.pipeline import IngestOptions, run_ingestion

    def fail_check(*_):
        raise SQLAlchemyError("synthetic detector query failure")

    monkeypatch.setattr(DuplicateDetector, "check", fail_check)
    run, result = run_ingestion(session, IngestOptions(index=False), raw_articles=[_raw(99)])
    assert result.failures == 1
    assert run.config["duplicate_detection"]["diagnostics"]["checked_articles"] == 0


def test_live_disappearance_does_not_inflate_scored_candidates(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import delete

    from newstrace.models import Article, ArticleSignature

    for i in range(3):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News"))
    session.commit()
    detector = DuplicateDetector(session, max_candidates=2)
    select_ids = detector._candidate_ids

    def disappearing(article):
        ids = select_ids(article)
        session.execute(delete(ArticleSignature).where(ArticleSignature.article_id == ids[0]))
        session.execute(delete(Article).where(Article.id == ids[0]))
        session.flush()
        return ids

    monkeypatch.setattr(detector, "_candidate_ids", disappearing)
    assert detector.check(normalize_article(_raw(99))).is_duplicate
    assert detector.last_diagnostics.truncated
    assert detector.last_candidate_count == detector.last_diagnostics.candidates_scored == 1


def test_review_links_are_bounded_but_totals_cover_every_check() -> None:
    from newstrace.ingestion.diagnostics import CandidateDiagnostics, DuplicateDetectionStats

    left, right = DuplicateDetectionStats(), DuplicateDetectionStats()
    limited = CandidateDiagnostics("indexed", 2, True)
    for i in range(18):
        stats = left if i < 7 else right
        stats.record(limited, is_duplicate=False, canonical_url=f"https://example.test/{i}")
    assert len(right.truncated_unmatched_urls) == 10
    left.merge(right)
    assert left.checked_articles == left.truncated_unmatched_checks == 18
    assert left.candidates_scored == 36
    assert left.truncated_unmatched_urls == [f"https://example.test/{i}" for i in range(10)]
    exported = left.as_dict()
    exported["truncated_unmatched_urls"].append("not retained")
    assert len(left.truncated_unmatched_urls) == 10
    # Matched and untruncated inputs are never presented as unmatched review links.
    left.record(limited, is_duplicate=True, canonical_url="https://matched.test")
    left.record(
        CandidateDiagnostics("indexed", 1), is_duplicate=False, canonical_url="https://full.test"
    )
    assert len(left.truncated_unmatched_urls) == 10


def test_cli_failed_fetch_reports_unavailable_instead_of_zero(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from newstrace.cli import app

    def failed_fetch(*_):
        raise RuntimeError("synthetic offline failure")

    monkeypatch.setattr("newstrace.ingestion.pipeline.collect_raw_articles", failed_fetch)
    result = CliRunner().invoke(app, ["ingest", "--source", "fixtures", "--no-index"])
    assert result.exit_code == 0
    assert "diagnostics unavailable" in result.output
    assert "near_checks=0" not in result.output
