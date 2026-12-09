"""Embedding coverage is a stored-population audit, not a quality certificate."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, event
from sqlalchemy.orm import Session

from newstrace.embedding_coverage import embedding_coverage
from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.embedder import HashingEmbedder


def test_embedding_coverage_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/health/embeddings?limit=1")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "hashing-ngram-v1-384"
    assert body["dimension"] == 384
    assert body["full_fit_version"] == "identity"
    assert body["totals"]["article_count"] == 4
    assert body["totals"]["matching_full_count"] == 4
    assert body["totals"]["matching_duplicate_count"] == 1
    assert body["totals"]["missing_full_count"] == 0
    assert body["representation_count"] == 1
    assert body["representations"][0]["article_count"] == 4
    assert body["representations"][0]["invalid_size_count"] == 0
    assert body["limit"] == 1
    assert body["offset"] == 0
    assert "not a guarantee" in body["note"]


def add_reports(session: Session, count: int) -> list[Article]:
    reports = [
        Article(
            url=f"https://fixture.example/{i}",
            canonical_url=f"https://fixture.example/{i}",
            title=f"Report {i}",
            source_domain="fixture.example",
            normalized_text_hash=f"text-{i}",
            normalized_title_hash=f"title-{i}",
            is_near_duplicate=i == 0,
        )
        for i in range(count)
    ]
    session.add_all(reports)
    session.flush()
    return reports


def add_vector(
    session: Session,
    article: Article,
    *,
    model: str = "hashing-ngram-v1-8",
    dimension: int = 8,
    method: str = "full",
    fit: str = "identity",
    blob: bytes | None = b"\0" * 32,
) -> EmbeddingRecord:
    row = EmbeddingRecord(
        article_id=article.id,
        model_name=model,
        dimension=dimension,
        method=method,
        fit_version=fit,
        cache_key=f"{article.id}:{model}:{method}:{dimension}:{fit}",
        vector_blob=blob,
    )
    session.add(row)
    session.flush()
    return row


def test_models_dimensions_fits_copies_and_missing_vectors(session: Session) -> None:
    a = add_reports(session, 6)
    add_vector(session, a[0], fit="old-fit")
    add_vector(session, a[0])
    add_vector(session, a[0], model="foreign")
    add_vector(session, a[0], method="svd", dimension=2, fit="reduced", blob=b"\0" * 8)
    add_vector(session, a[1], dimension=9, blob=b"\0" * 36)
    add_vector(session, a[2], model="foreign")
    add_vector(session, a[3], method="svd", dimension=2, fit="reduced", blob=b"\0" * 8)
    add_vector(session, a[5], blob=b"bad")
    session.commit()
    session.expunge_all()
    audit = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert audit.full_fit_version == "identity"
    assert audit.totals.model_dump() == {
        "article_count": 6,
        "duplicate_count": 1,
        "matching_full_count": 1,
        "matching_duplicate_count": 1,
        "missing_full_count": 5,
        "uncovered_with_records_count": 4,
        "no_vector_count": 1,
        "stored_vector_count": 8,
    }
    assert audit.representation_count == 5
    full = next(
        r
        for r in audit.representations
        if r.model_name == audit.model_name
        and r.method == "full"
        and r.dimension == 8
        and r.fit_version == "identity"
    )
    assert (full.article_count, full.invalid_size_count) == (2, 1)
    assert len(session.identity_map) == 0


def test_newest_fit_is_scoped_and_does_not_union_historical_coverage(session: Session) -> None:
    a = add_reports(session, 2)
    add_vector(session, a[0], fit="zzz-old")
    add_vector(session, a[1], fit="zzz-old")
    add_vector(session, a[0], fit="aaa-new")
    add_vector(session, a[1], model="foreign", fit="foreign-newest")
    add_vector(session, a[1], dimension=9, fit="wrong-width-newest")
    add_vector(session, a[1], method="svd", fit="compressed-newest")
    audit = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert audit.full_fit_version == "aaa-new"
    assert audit.totals.matching_full_count == 1
    assert audit.totals.uncovered_with_records_count == 1
    assert audit.totals.no_vector_count == 0
    # Selecting a different actual encoder changes coverage, not stored data.
    foreign = embedding_coverage(session, embedder=HashingEmbedder(8, name="foreign"))
    assert foreign.full_fit_version is None
    assert foreign.totals.matching_full_count == 0
    assert foreign.totals.stored_vector_count == 6


@pytest.mark.parametrize("blob", [None, b"", b"bad", b"\0" * 28, b"\0" * 36])
def test_null_empty_and_wrong_size_payloads_are_uncovered(session: Session, blob) -> None:
    article = add_reports(session, 1)[0]
    record = add_vector(session, article, blob=blob)
    record.vector_path = "/nonexistent/path-only-vector.npy"
    session.flush()
    result = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert result.full_fit_version == "identity"
    assert result.totals.matching_full_count == 0
    assert result.totals.uncovered_with_records_count == 1
    assert result.representations[0].invalid_size_count == 1


def test_newest_corrupt_fit_does_not_fall_back_silently(session: Session) -> None:
    a = add_reports(session, 1)[0]
    add_vector(session, a, fit="old")
    add_vector(session, a, fit="new", blob=None)
    result = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert result.full_fit_version == "new"
    assert result.totals.matching_full_count == 0


@pytest.mark.parametrize("dimension", [0, -2])
def test_invalid_stored_dimensions_remain_visible(session: Session, dimension: int) -> None:
    add_vector(session, add_reports(session, 1)[0], dimension=dimension, blob=b"")
    result = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert result.full_fit_version is None
    assert result.representations[0].invalid_size_count == 1
    assert result.totals.uncovered_with_records_count == 1


def test_inventory_paging_preserves_whole_corpus_counts(session: Session) -> None:
    a = add_reports(session, 31)
    for i, article in reversed(list(enumerate(a))):
        add_vector(session, article, model=f"model-{i:02}")
    session.commit()
    first = embedding_coverage(session, embedder=HashingEmbedder(8), limit=10)
    last = embedding_coverage(session, embedder=HashingEmbedder(8), limit=10, offset=30)
    beyond = embedding_coverage(session, embedder=HashingEmbedder(8), limit=1, offset=100)
    assert first.totals == last.totals == beyond.totals
    assert first.totals.article_count == 31
    assert first.representation_count == last.representation_count == 31
    assert [r.model_name for r in first.representations] == [f"model-{i:02}" for i in range(10)]
    assert [r.model_name for r in last.representations] == ["model-30"]
    assert beyond.representations == []
    assert beyond.offset == 100


def test_inventory_order_covers_every_group_key(session: Session) -> None:
    a = add_reports(session, 1)[0]
    for model, method, dimension, fit in [
        ("z", "full", 8, "a"),
        ("a", "svd", 2, "a"),
        ("a", "full", 8, "b"),
        ("a", "full", 9, "a"),
        ("a", "full", 8, "a"),
    ]:
        add_vector(session, a, model=model, method=method, dimension=dimension, fit=fit)
    result = embedding_coverage(session, embedder=HashingEmbedder(8))
    keys = [(r.model_name, r.method, r.dimension, r.fit_version) for r in result.representations]
    assert keys == sorted(keys)
    assert result.totals.article_count == 1
    assert result.totals.stored_vector_count == 5


def test_deleted_articles_leave_no_inventory(session: Session) -> None:
    add_vector(session, add_reports(session, 1)[0])
    session.commit()
    session.execute(delete(Article))
    session.commit()
    audit = embedding_coverage(session, embedder=HashingEmbedder(8))
    assert audit.totals.article_count == audit.representation_count == 0
    assert audit.totals.stored_vector_count == 0
    assert audit.representations == []


@pytest.mark.parametrize("count", [0, 1, 1201])
def test_three_selects_no_hydration_encoding_or_vector_decoding(
    session: Session, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    for article in add_reports(session, count):
        add_vector(session, article)
    session.commit()
    session.expunge_all()
    statements = []

    def record(_conn, _cursor, statement, _parameters, _context, _many):
        statements.append(statement)

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit must not load or encode vectors/projectors")

    monkeypatch.setattr(HashingEmbedder, "encode", forbidden)
    monkeypatch.setattr("newstrace.representations.embedder.from_blob", forbidden)
    monkeypatch.setattr("newstrace.representations.projection.load_projector", forbidden)
    bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        audit = embedding_coverage(session, embedder=HashingEmbedder(8))
    finally:
        event.remove(bind, "before_cursor_execute", record)
    assert audit.totals.article_count == count
    assert audit.totals.matching_full_count == count
    assert len(statements) == 3
    assert all(sql.lstrip().startswith("SELECT") for sql in statements)
    assert not session.identity_map
    assert not session.new and not session.dirty and not session.deleted
    assert len(audit.representations) <= 25


@pytest.mark.parametrize(
    "limit,offset", [(0, 0), (201, 0), (True, 0), (1.5, 0), (1, -1), (1, True), (1, 2**63)]
)
def test_service_rejects_invalid_page_controls(session: Session, limit, offset) -> None:
    with pytest.raises(ValueError):
        embedding_coverage(session, embedder=HashingEmbedder(8), limit=limit, offset=offset)


@pytest.mark.parametrize(
    "query", ["limit=0", "limit=201", "offset=-1", f"offset={2**63}", "limit=1.5"]
)
def test_api_rejects_invalid_page_controls(api_client: TestClient, query: str) -> None:
    assert api_client.get(f"/health/embeddings?{query}").status_code == 422


def test_endpoint_uses_actual_auto_fallback_without_encoding(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from newstrace.representations import embedder

    def offline(*args, **kwargs):
        raise ImportError("Synthetic offline encoder")

    def no_encode(*args, **kwargs):
        raise AssertionError("Health must not encode")

    monkeypatch.setenv("NEWSTRACE_EMBEDDING_BACKEND", "auto")
    monkeypatch.setenv("NEWSTRACE_EMBEDDING_MODEL", "configured-but-unavailable")
    monkeypatch.setattr(embedder, "SentenceTransformerEmbedder", offline)
    monkeypatch.setattr(embedder.HashingEmbedder, "encode", no_encode)
    from newstrace.config import reset_caches

    reset_caches()
    embedder.reset_embedder()
    body = api_client.get("/health/embeddings").json()
    assert body["model_name"] == "hashing-ngram-v1-384"
    assert body["totals"]["matching_full_count"] == 4


def test_empty_api_and_openapi_contract(session: Session) -> None:
    from newstrace.api.app import create_app

    with TestClient(create_app()) as client:
        response = client.get("/health/embeddings")
        assert response.status_code == 200
        body = response.json()
        assert body["full_fit_version"] is None
        assert set(body["totals"].values()) == {0}
        assert body["representations"] == []
        schema = client.get("/openapi.json").json()
        assert "/health/embeddings" in schema["paths"]
        assert "EmbeddingCoverageResponse" in schema["components"]["schemas"]
