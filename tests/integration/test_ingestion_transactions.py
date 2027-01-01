"""Recoverable row failures must not commit or discard another article's work."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from newstrace.api.app import create_app
from newstrace.db import get_session_factory
from newstrace.ingestion import pipeline
from newstrace.ingestion.base import RawArticle
from newstrace.models import Article, ArticleSignature, EmbeddingRecord, IngestionRun, StoryCluster
from newstrace.representations.registry import ensure_embeddings
from tests.conftest import BASE_TIME


def report(name: str) -> RawArticle:
    return RawArticle(
        url=f"https://reports.example/{name}",
        title=f"{name} research bulletin",
        published_at=BASE_TIME,
    )


def reject_article(session: Session, *, stage: str) -> None:
    """Use SQLite's real constraint-error path rather than a mock exception."""
    if stage == "insert":
        condition = "NEW.title = 'Rejected research bulletin'"
        table = "articles"
    else:
        condition = (
            "NEW.article_id IN (SELECT id FROM articles WHERE title = 'Rejected research bulletin')"
        )
        table = "article_signatures"
    session.execute(
        text(
            f"CREATE TRIGGER reject_record BEFORE INSERT ON {table} WHEN {condition} "
            "BEGIN SELECT RAISE(ABORT, 'deliberate row failure'); END"
        )
    )
    session.commit()


def stored_urls(session: Session) -> set[str]:
    return set(session.scalars(select(Article.canonical_url)))


@pytest.mark.parametrize("stage", ["insert", "signatures"])
def test_row_failure_preserves_caller_work_and_successful_neighbors(
    session: Session, stage: str
) -> None:
    reject_article(session, stage=stage)
    marker = StoryCluster(display_title="Uncommitted caller work")
    session.add(marker)
    reports = [report(name) for name in ("Earlier", "Rejected", "Later")]
    result = pipeline.persist_articles(session, reports)
    assert (result.inserted, result.duplicates, result.skipped, result.failures) == (2, 0, 0, 1)
    assert session.scalar(select(StoryCluster.id)) == marker.id
    session.commit()
    with Session(session.get_bind()) as reader:
        assert stored_urls(reader) == {reports[0].url, reports[2].url}
        assert set(result.article_ids) == set(reader.scalars(select(Article.id)))
        assert reader.scalar(select(StoryCluster.display_title)) == marker.display_title
        assert set(reader.scalars(select(ArticleSignature.article_id))) == set(result.article_ids)
        assert set(reader.scalars(text("SELECT rowid FROM articles_fts"))) == set(
            result.article_ids
        )


def test_late_flush_failure_removes_article_signatures_and_fulltext(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = pipeline.index_article_text

    def index_then_fail(db: Session, article: Article) -> bool:
        written = original(db, article)
        if article.title.startswith("Rejected"):
            # FTS has already been written; fail the subsequent ORM flush.
            db.add(ArticleSignature(article_id=-1, kind="invalid", value="foreign key"))
        return written

    monkeypatch.setattr(pipeline, "index_article_text", index_then_fail)
    reports = [report(name) for name in ("Earlier", "Rejected", "Later")]
    result = pipeline.persist_articles(session, reports)
    session.commit()
    with Session(session.get_bind()) as reader:
        assert stored_urls(reader) == {reports[0].url, reports[2].url}
        assert result.inserted == 2 and result.failures == 1
        assert set(result.article_ids) == set(reader.scalars(select(Article.id)))
        assert set(reader.scalars(select(ArticleSignature.article_id))) == set(result.article_ids)
        assert set(reader.scalars(text("SELECT rowid FROM articles_fts"))) == set(
            result.article_ids
        )


def test_caller_rollback_undoes_all_persistence_side_effects(session: Session) -> None:
    result = pipeline.persist_articles(session, [report("Rollback")])
    assert result.inserted == 1
    session.rollback()
    with Session(session.get_bind()) as reader:
        assert stored_urls(reader) == set()
        assert list(reader.scalars(select(ArticleSignature.id))) == []
        assert list(reader.scalars(text("SELECT rowid FROM articles_fts"))) == []


def article_state(session: Session, article_id: int) -> tuple:
    """Capture persisted metadata, blocking keys, full text and cached vectors."""
    return (
        session.execute(
            select(
                Article.description,
                Article.excerpt,
                Article.published_at,
                Article.normalized_text_hash,
                Article.simhash,
            ).where(Article.id == article_id)
        ).one(),
        session.execute(
            select(ArticleSignature.kind, ArticleSignature.value)
            .where(ArticleSignature.article_id == article_id)
            .order_by(ArticleSignature.kind, ArticleSignature.value)
        ).all(),
        session.execute(
            text("SELECT title, body FROM articles_fts WHERE rowid = :id"), {"id": article_id}
        ).one(),
        session.execute(
            select(EmbeddingRecord.id, EmbeddingRecord.cache_key, EmbeddingRecord.vector_blob)
            .where(EmbeddingRecord.article_id == article_id)
            .order_by(EmbeddingRecord.id)
        ).all(),
    )


@pytest.mark.parametrize("stage", ["signatures", "fulltext", "flush"])
def test_failed_enrichment_restores_metadata_indexes_and_embeddings(
    session: Session, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    original_report = report("Existing").model_copy(update={"published_at": None})
    article_id = pipeline.persist_articles(session, [original_report]).article_ids[0]
    article = session.get(Article, article_id)
    assert article is not None
    ensure_embeddings(session, [article])
    session.commit()
    before = article_state(session, article_id)
    assert before[3], "rollback must restore a real deleted embedding"

    target = "index_article" if stage == "signatures" else "index_article_text"
    original = getattr(pipeline, target)

    def index_then_fail(db: Session, candidate: Article):
        result = original(db, candidate)
        if candidate.id == article_id:
            if stage == "flush":
                db.add(ArticleSignature(article_id=-1, kind="invalid", value="foreign key"))
            else:
                # Fail after applying the real index mutation.
                db.execute(text("INSERT INTO absent_enrichment_table VALUES (1)"))
        return result

    monkeypatch.setattr(pipeline, target, index_then_fail)
    enriched = original_report.model_copy(
        update={"description": "Updated unique zeppelin evidence.", "published_at": BASE_TIME}
    )
    later = report("Later")
    result = pipeline.persist_articles(session, [enriched, later])
    assert (result.inserted, result.skipped, result.failures) == (1, 0, 1)
    assert article_id not in result.article_ids
    assert session.is_active
    session.commit()
    with Session(session.get_bind()) as reader:
        assert article_state(reader, article_id) == before
        assert stored_urls(reader) == {original_report.url, later.url}


def test_successful_enrichment_survives_a_later_failed_article(session: Session) -> None:
    reject_article(session, stage="signatures")
    existing = report("Existing")
    article_id = pipeline.persist_articles(session, [existing]).article_ids[0]
    session.commit()
    result = pipeline.persist_articles(
        session,
        [
            existing.model_copy(update={"description": "Unique zeppelin evidence."}),
            report("Rejected"),
            report("Later"),
        ],
    )
    session.commit()
    with Session(session.get_bind()) as reader:
        article = reader.get(Article, article_id)
        assert article is not None and article.excerpt == "Unique zeppelin evidence."
        assert (
            reader.scalar(
                text("SELECT rowid FROM articles_fts WHERE articles_fts MATCH 'zeppelin'")
            )
            == article_id
        )
        assert result.article_ids[0] == article_id
        assert (result.inserted, result.skipped, result.failures) == (1, 1, 1)
        assert stored_urls(reader) == {existing.url, report("Later").url}


@pytest.mark.parametrize("stage", ["insert", "signatures", "lookup"])
def test_run_counts_and_downstream_indexing_match_committed_articles(
    session: Session, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    if stage == "lookup":
        original = pipeline.DuplicateDetector.check

        def failing_lookup(detector, normalized):
            if normalized.title.startswith("Rejected"):
                detector.session.execute(text("SELECT * FROM absent_dedup_table"))
            return original(detector, normalized)

        monkeypatch.setattr(pipeline.DuplicateDetector, "check", failing_lookup)
    else:
        reject_article(session, stage=stage)
    reports = [report(name) for name in ("Earlier", "Rejected", "Later")]
    run, result = pipeline.run_ingestion(
        session, pipeline.IngestOptions(index=True), raw_articles=reports
    )
    with Session(session.get_bind()) as reader:
        audit = reader.get(IngestionRun, run.id)
        assert audit is not None and audit.status == "completed_with_errors"
        assert audit.finished_at is not None
        assert (audit.fetched_count, audit.inserted_count, audit.failure_count) == (3, 2, 1)
        assert "persist:" in audit.errors["messages"][0]
        assert stored_urls(reader) == {reports[0].url, reports[2].url}
        assert set(result.article_ids) == set(reader.scalars(select(Article.id)))
        assert set(reader.scalars(select(EmbeddingRecord.article_id))) == set(result.article_ids)
        assert list(reader.scalars(text("PRAGMA foreign_key_check"))) == []


def test_invalid_pending_caller_state_raises_instead_of_becoming_a_row_failure(
    session: Session,
) -> None:
    session.add(ArticleSignature(article_id=-1, kind="invalid", value="caller"))
    with pytest.raises(IntegrityError):
        pipeline.persist_articles(session, [report("Never reached")])
    session.rollback()
    assert not stored_urls(session)


def test_persistence_is_not_visible_to_other_sessions_before_caller_commit(
    session: Session,
) -> None:
    result = pipeline.persist_articles(session, [report("Uncommitted")])
    with Session(session.get_bind()) as reader:
        assert stored_urls(reader) == set()
        assert list(reader.scalars(text("SELECT rowid FROM articles_fts"))) == []
    session.commit()
    with Session(session.get_bind()) as reader:
        assert set(reader.scalars(select(Article.id))) == set(result.article_ids)


def test_persistence_respects_an_existing_outer_transaction_and_savepoint(session: Session) -> None:
    session.add(StoryCluster(display_title="Caller marker"))
    session.flush()
    with session.begin_nested() as caller_savepoint:
        result = pipeline.persist_articles(session, [report("Nested")])
        assert result.inserted == 1
        caller_savepoint.rollback()
    session.commit()
    assert not stored_urls(session)
    assert session.scalar(select(StoryCluster.display_title)) == "Caller marker"


def test_persistence_propagates_a_transaction_wide_sqlite_failure(session: Session) -> None:
    session.execute(
        text(
            "CREATE TRIGGER reject_transaction BEFORE INSERT ON articles "
            "WHEN NEW.title = 'Rejected research bulletin' "
            "BEGIN SELECT RAISE(ROLLBACK, 'transaction lost'); END"
        )
    )
    session.commit()
    with pytest.raises(OperationalError, match="savepoint"):
        pipeline.persist_articles(session, [report("Earlier"), report("Rejected"), report("Later")])
    session.rollback()
    assert not stored_urls(session)


def test_fatal_persistence_failure_discards_pass_and_records_failed_audit(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = pipeline.index_article_text

    def unexpected_failure(db: Session, article: Article) -> bool:
        written = original(db, article)
        if article.title.startswith("Rejected"):
            raise RuntimeError("unexpected persistence failure")
        return written

    monkeypatch.setattr(pipeline, "index_article_text", unexpected_failure)
    run, result = pipeline.run_ingestion(
        session,
        pipeline.IngestOptions(index=False),
        raw_articles=[report("Earlier"), report("Rejected"), report("Later")],
    )
    assert result.article_ids == []
    assert (result.fetched, result.inserted, result.failures) == (3, 0, 1)
    with Session(session.get_bind()) as reader:
        audit = reader.get(IngestionRun, run.id)
        assert audit is not None and audit.status == "failed"
        assert audit.fetched_count == 3 and audit.inserted_count == 0
        assert audit.finished_at is not None
        assert audit.errors == {"persist": "RuntimeError: unexpected persistence failure"}
        assert not stored_urls(reader)
        assert list(reader.scalars(select(ArticleSignature.id))) == []
        assert list(reader.scalars(text("SELECT rowid FROM articles_fts"))) == []


@pytest.mark.parametrize("failure", ["flush", "runtime"])
def test_api_records_index_failure_after_rolling_back_partial_indexing(
    session: Session, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    reports = [report("Earlier"), report("Later")]
    monkeypatch.setattr(pipeline, "collect_raw_articles", lambda *_: reports)

    def failing_assignment(clusterer, article, vector):
        clusterer.session.add(StoryCluster(display_title="Partial index"))
        clusterer.session.flush()
        if failure == "flush":
            clusterer.session.add(ArticleSignature(article_id=-1, kind="invalid", value="index"))
            clusterer.session.flush()
        raise RuntimeError("indexing interrupted")

    monkeypatch.setattr("newstrace.pipeline.OnlineClusterer.assign", failing_assignment)
    with TestClient(create_app()) as client:
        response = client.post("/ingestion/runs", json={"source": "fixtures", "index": True})
        assert response.status_code == 201, response.text
        audit = response.json()
        assert audit["status"] == "completed_with_errors"
        assert audit["inserted_count"] == 2
        assert audit["errors"]["index"]
        assert client.get(f"/ingestion/runs/{audit['id']}").json() == audit
    with get_session_factory()() as reader:
        assert stored_urls(reader) == {item.url for item in reports}
        assert list(reader.scalars(select(EmbeddingRecord.id))) == []
        assert list(reader.scalars(select(StoryCluster.id))) == []
        assert set(reader.scalars(text("SELECT rowid FROM articles_fts"))) == set(
            reader.scalars(select(Article.id))
        )
