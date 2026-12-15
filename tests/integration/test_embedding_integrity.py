"""Cache integrity contracts exercise persisted records without model downloads."""

from __future__ import annotations

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.config import get_settings
from newstrace.ingestion.pipeline import persist_articles
from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.embedder import HashingEmbedder
from newstrace.representations.registry import ensure_embeddings


@pytest.mark.parametrize("change", ["text", "preprocessing", "null", "empty", "size", "nan", "inf"])
def test_rejects_invalid_cache_before_encoding_pending(
    session: Session, raw_articles: list, change: str
) -> None:
    persist_articles(session, raw_articles)
    session.commit()
    articles = list(session.scalars(select(Article).order_by(Article.id)))
    encoder = HashingEmbedder(32)
    record = ensure_embeddings(session, articles[:1], embedder=encoder)[0]
    session.commit()
    settings = get_settings().model_copy()
    if change == "text":
        articles[0].excerpt = "A corrected report with different facts."
    elif change == "preprocessing":
        settings.preprocessing_version = "v2"
    elif change == "null":
        record.vector_blob = None
    elif change == "empty":
        record.vector_blob = b""
    elif change == "size":
        record.vector_blob = b"broken"
    else:
        values = np.ones(32, dtype=np.float32)
        values[0] = np.nan if change == "nan" else np.inf
        record.vector_blob = values.tobytes()
    session.commit()
    before = (record.cache_key, record.vector_blob)

    def unexpected_encode(texts: list[str]) -> np.ndarray:
        pytest.fail("cache integrity must be checked before encoding pending articles")

    encoder.encode = unexpected_encode
    with pytest.raises(ValueError, match="audit-embeddings"):
        ensure_embeddings(session, articles, embedder=encoder, settings=settings)
    assert (record.cache_key, record.vector_blob) == before
    assert len(list(session.scalars(select(EmbeddingRecord)))) == 1
    assert not session.new


@pytest.fixture
def reports(session: Session, raw_articles: list) -> list[Article]:
    persist_articles(session, raw_articles)
    session.commit()
    return list(session.scalars(select(Article).order_by(Article.id)))


def test_reuses_zero_and_normalized_text_without_encoding(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = HashingEmbedder(32)
    reports[0].title = ""
    reports[0].excerpt = ""
    reports[0].description = ""
    reports[1].excerpt = "An unchanged report."
    first = ensure_embeddings(session, reports, embedder=encoder)
    session.commit()
    snapshots = {r.id: (r.cache_key, r.vector_blob) for r in first}
    reports[1].excerpt = "  An   unchanged report.  "
    session.commit()
    monkeypatch.setattr(encoder, "encode", lambda _: pytest.fail("valid cache recomputed"))
    again = ensure_embeddings(session, reports, embedder=encoder)
    assert {r.id: (r.cache_key, r.vector_blob) for r in again} == snapshots
    from newstrace.representations.integrity import audit_embeddings

    audit = audit_embeddings(session, embedder=encoder, batch_size=1)
    assert audit.checked_records == len(reports)
    assert audit.zero_vectors == 1
    assert audit.invalid_records == 0


@pytest.mark.parametrize("foreign", ["dimension", "fit", "model", "method"])
def test_does_not_reuse_or_rewrite_other_identities(
    session: Session, reports: list[Article], foreign: str
) -> None:
    encoder = HashingEmbedder(32)
    prior = ensure_embeddings(session, reports[:1], embedder=encoder)[0]
    if foreign == "dimension":
        prior.dimension = 16
    elif foreign == "fit":
        prior.fit_version = "historical"
    elif foreign == "model":
        prior.model_name = "other-model"
    else:
        prior.method = "svd"
    prior.vector_blob = b"historical-bytes"
    session.commit()
    snapshot = (
        prior.model_name,
        prior.method,
        prior.dimension,
        prior.fit_version,
        prior.vector_blob,
    )
    current = ensure_embeddings(session, reports[:1], embedder=encoder)
    session.commit()
    assert len(current) == 1 and current[0].id != prior.id
    assert (
        prior.model_name,
        prior.method,
        prior.dimension,
        prior.fit_version,
        prior.vector_blob,
    ) == snapshot
    from newstrace.representations.integrity import audit_embeddings

    audit = audit_embeddings(session, embedder=encoder)
    assert audit.checked_records == 1
    assert audit.invalid_records == 0


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((1, 32)),
        np.zeros((5, 32)),
        np.zeros((4, 16)),
        np.zeros(128),
        np.zeros((4, 32, 1)),
        np.full((4, 32), np.nan),
        np.full((4, 32), np.inf),
        [["invalid"]] * 4,
    ],
)
def test_bad_encoder_output_never_adds_partial_batch(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch, output: object
) -> None:
    encoder = HashingEmbedder(32)
    monkeypatch.setattr(encoder, "encode", lambda _: output)
    with pytest.raises((ValueError, TypeError)):
        ensure_embeddings(session, reports, embedder=encoder)
    # A caller that catches an encoding error and commits cannot persist a prefix.
    session.commit()
    assert list(session.scalars(select(EmbeddingRecord))) == []


def test_pending_encoder_failure_preserves_existing_rows(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = HashingEmbedder(32)
    row = ensure_embeddings(session, reports[:1], embedder=encoder)[0]
    session.commit()
    before = (row.id, row.cache_key, row.vector_blob)
    monkeypatch.setattr(encoder, "encode", lambda _: np.zeros((1, 32)))
    with pytest.raises(ValueError, match="shape"):
        ensure_embeddings(session, reports, embedder=encoder)
    session.commit()
    assert [
        (r.id, r.cache_key, r.vector_blob) for r in session.scalars(select(EmbeddingRecord))
    ] == [before]


def test_audit_reports_all_problems_and_bounds_details(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch
) -> None:
    from newstrace.representations.integrity import audit_embeddings

    encoder = HashingEmbedder(32)
    rows = ensure_embeddings(session, reports, embedder=encoder)
    rows[0].cache_key = "stale"
    rows[0].vector_blob = None
    rows[1].vector_blob = b"bad-size"
    rows[2].vector_blob = np.full(32, np.nan, dtype=np.float32).tobytes()
    rows[3].vector_blob = np.zeros(32, dtype=np.float32).tobytes()
    session.commit()
    monkeypatch.setattr(encoder, "encode", lambda _: pytest.fail("audit encoded text"))
    before = [(r.id, r.cache_key, r.vector_blob) for r in rows]
    audit = audit_embeddings(session, embedder=encoder, batch_size=1, max_issues=2)
    assert audit.checked_records == 4
    assert audit.invalid_records == 3
    assert audit.zero_vectors == 1
    assert audit.problem_counts == {
        "invalid_blob_size": 1,
        "missing_blob": 1,
        "nonfinite_vector": 1,
        "stale_cache_key": 1,
    }
    assert [i.record_id for i in audit.issues] == [rows[0].id, rows[1].id]
    assert audit.issues[0].problems == ["stale_cache_key", "missing_blob"]
    assert audit.omitted_issues == 1
    assert audit.upper_record_id == rows[-1].id
    assert [(r.id, r.cache_key, r.vector_blob) for r in rows] == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": 401},
        {"batch_size": True},
        {"batch_size": 1.5},
        {"max_issues": -1},
        {"max_issues": 101},
        {"max_issues": False},
    ],
)
def test_invalid_controls_fail_before_encoder_resolution(
    session: Session, monkeypatch: pytest.MonkeyPatch, kwargs: dict
) -> None:
    from newstrace.representations import integrity

    monkeypatch.setattr(integrity, "get_embedder", lambda _: pytest.fail("encoder initialized"))
    with pytest.raises(ValueError):
        integrity.audit_embeddings(session, **kwargs)


def test_empty_audit_does_not_claim_missing_article_coverage(
    session: Session, reports: list[Article]
) -> None:
    from newstrace.representations.integrity import audit_embeddings

    audit = audit_embeddings(session, embedder=HashingEmbedder(32), max_issues=0)
    assert audit.checked_records == audit.invalid_records == audit.upper_record_id == 0
    assert audit.issues == [] and audit.problem_counts == {}
    assert len(reports) == 4


def test_audit_does_not_autoflush_caller_changes(session: Session, reports: list[Article]) -> None:
    from newstrace.representations.integrity import audit_embeddings

    encoder = HashingEmbedder(32)
    row = ensure_embeddings(session, reports[:1], embedder=encoder)[0]
    session.commit()
    reports[0].title = "Uncommitted correction"
    row.vector_blob = None
    audit = audit_embeddings(session, embedder=encoder)
    assert audit.invalid_records == 0  # persisted state, not caller's uncommitted edits
    assert reports[0] in session.dirty and row in session.dirty
    session.rollback()


def test_audit_cli_exit_codes_and_no_schema_bootstrap(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from typer.testing import CliRunner

    from newstrace import cli
    from newstrace.representations import integrity

    encoder = HashingEmbedder(32)
    monkeypatch.setattr(integrity, "get_embedder", lambda _: encoder)
    monkeypatch.setattr(cli, "_bootstrap", lambda: pytest.fail("audit initialized schema"))
    runner = CliRunner()
    empty = runner.invoke(cli.app, ["audit-embeddings"])
    assert empty.exit_code == 0, empty.output
    assert json.loads(empty.stdout)["checked_records"] == 0
    row = ensure_embeddings(session, reports[:1], embedder=encoder)[0]
    row.vector_blob = b"bad"
    session.commit()
    bad = runner.invoke(cli.app, ["audit-embeddings", "--batch-size", "1", "--max-issues", "0"])
    assert bad.exit_code == 1, bad.output
    payload = json.loads(bad.stdout)
    assert payload["invalid_records"] == payload["omitted_issues"] == 1
    assert payload["issues"] == []
    assert payload["model_name"] == encoder.name
    assert payload["fit_version"] == "identity"
    assert runner.invoke(cli.app, ["audit-embeddings", "--batch-size", "401"]).exit_code == 2
    session.refresh(row)
    assert row.vector_blob == b"bad"


def test_indexing_rejects_stale_cache_without_changing_research_state(
    populated_session: Session,
) -> None:
    from newstrace.models import Base
    from newstrace.pipeline import index_articles
    from newstrace.representations.integrity import EmbeddingIntegrityError

    session = populated_session
    article = session.scalars(select(Article).order_by(Article.id)).first()
    assert article is not None
    article.excerpt = "Corrected report: the previous figure was withdrawn."
    session.commit()
    snapshots = {
        table.name: list(session.execute(select(table))) for table in Base.metadata.sorted_tables
    }
    with pytest.raises(EmbeddingIntegrityError, match="stale_cache_key") as exc:
        index_articles(session, [article.id])
    assert exc.value.article_id == article.id
    session.commit()
    assert {
        table.name: list(session.execute(select(table))) for table in Base.metadata.sorted_tables
    } == snapshots


def test_large_audit_uses_keyset_pages_without_orm_hydration(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import event, insert

    from newstrace.representations.embedder import cache_key
    from newstrace.representations.integrity import audit_embeddings

    encoder = HashingEmbedder(32)
    count = 1201
    session.execute(
        insert(Article),
        [
            {
                "id": 2 * i,
                "url": f"https://source.example/{i}",
                "canonical_url": f"https://source.example/{i}",
                "title": "Report",
                "source_domain": "source.example",
                "normalized_text_hash": str(i),
                "normalized_title_hash": str(i),
            }
            for i in range(1, count + 1)
        ],
    )
    session.execute(
        insert(EmbeddingRecord),
        [
            {
                "id": 3 * i,
                "article_id": 2 * i,
                "model_name": encoder.name,
                "method": "full",
                "dimension": encoder.dimension,
                "fit_version": "identity",
                "cache_key": cache_key(
                    "Report.", encoder.name, get_settings().preprocessing_version
                ),
                "vector_blob": np.zeros(32, dtype=np.float32).tobytes(),
            }
            for i in range(1, count + 1)
        ],
    )
    session.commit()
    session.expunge_all()
    selects: list[tuple[str, object]] = []
    hydrated: list[object] = []
    bind = session.get_bind()

    def observe(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            selects.append((statement, parameters))

    event.listen(bind, "before_cursor_execute", observe)
    event.listen(session, "loaded_as_persistent", lambda db, obj: hydrated.append(obj))
    monkeypatch.setattr(encoder, "encode", lambda _: pytest.fail("audit encoded"))
    try:
        report = audit_embeddings(session, embedder=encoder, batch_size=400)
    finally:
        event.remove(bind, "before_cursor_execute", observe)
    assert report.checked_records == report.zero_vectors == count
    assert report.upper_record_id == 3 * count
    assert report.invalid_records == 0
    assert len(selects) == 5  # one upper-ID lookup plus four actual batch reads
    pages = selects[1:]
    assert [params[-2] for _, params in pages] == [400, 400, 400, 400]
    assert [params[-4] for _, params in pages] == [0, 1200, 2400, 3600]
    assert all("embedding_records.id >" in sql for sql, _ in pages)
    assert all(len(params) == 8 for _, params in pages)
    assert hydrated == [] and len(session.identity_map) == 0


def test_audit_freezes_upper_id_and_tolerates_deleted_tail(
    session: Session, reports: list[Article], monkeypatch: pytest.MonkeyPatch
) -> None:
    from newstrace.representations import integrity
    from newstrace.representations.embedder import cache_key

    encoder = HashingEmbedder(32)
    rows = ensure_embeddings(session, reports[:3], embedder=encoder)
    session.commit()
    upper_id = rows[-1].id
    real_check = integrity.embedding_problems
    seen = 0

    def check_and_change(*args):
        nonlocal seen
        result = real_check(*args)
        seen += 1
        if seen == 1:
            session.delete(rows[-1])
            session.add(
                EmbeddingRecord(
                    id=upper_id + 1,
                    article_id=reports[-1].id,
                    model_name=encoder.name,
                    method="full",
                    dimension=32,
                    fit_version="identity",
                    cache_key=cache_key(
                        reports[-1].body_text, encoder.name, get_settings().preprocessing_version
                    ),
                    vector_blob=np.zeros(32, dtype=np.float32).tobytes(),
                )
            )
            session.flush()
        return result

    monkeypatch.setattr(integrity, "embedding_problems", check_and_change)
    report = integrity.audit_embeddings(session, embedder=encoder, batch_size=1)
    assert report.upper_record_id == upper_id
    assert report.checked_records == 2
    assert report.invalid_records == 0


def test_audit_cli_missing_schema_is_clear_and_does_not_initialize_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import inspect
    from typer.testing import CliRunner

    from newstrace import cli
    from newstrace.db import reset_engine
    from newstrace.representations import integrity

    engine = reset_engine(f"sqlite:///{tmp_path / 'uninitialized.db'}")
    monkeypatch.setattr(integrity, "get_embedder", lambda _: HashingEmbedder(32))
    result = CliRunner().invoke(cli.app, ["audit-embeddings"])
    assert result.exit_code == 2
    assert "apply migrations" in result.stderr
    assert result.stdout == ""
    assert inspect(engine).get_table_names() == []
