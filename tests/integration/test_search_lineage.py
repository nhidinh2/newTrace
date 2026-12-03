"""Serving must score queries and stored vectors in the same embedding space."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.config import get_settings
from newstrace.models import Article, EmbeddingRecord, ProjectionArtifact
from newstrace.representations.embedder import HashingEmbedder, get_embedder, to_blob
from newstrace.representations.projection import make_projector
from newstrace.representations.registry import (
    ensure_embeddings,
    latest_fit_version,
    load_vectors,
    store_vectors,
)
from newstrace.retrieval import index
from newstrace.search import SearchRequest, search
from tests.conftest import BASE_TIME


def _articles(session: Session) -> list[Article]:
    return list(session.scalars(select(Article).order_by(Article.id)))


def _foreign_vectors(session: Session, dimension: int = 384, method: str = "full") -> None:
    for article in _articles(session):
        session.add(
            EmbeddingRecord(
                article_id=article.id,
                model_name="foreign-model",
                method=method,
                dimension=dimension,
                fit_version="identity" if method == "full" else "foreign-fit",
                cache_key=f"foreign:{method}:{article.id}",
                vector_blob=to_blob(np.ones(dimension, dtype=np.float32)),
            )
        )
    session.commit()


@pytest.mark.parametrize("dimension", [384, 17])
def test_api_ignores_other_models_without_duplicates_or_shape_errors(
    api_client: TestClient,
    populated_session: Session,
    dimension: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("newstrace.retrieval.rerank.utcnow", lambda: BASE_TIME)
    index.invalidate()
    payload = {"query": "Atlas agent benchmark", "top_k": 10, "include_duplicates": True}
    before = api_client.post("/search", json=payload).json()
    _foreign_vectors(populated_session, dimension)
    after = api_client.post("/search", json=payload)
    assert after.status_code == 200
    assert after.json()["results"] == before["results"]
    assert len({r["article_id"] for r in after.json()["results"]}) == len(before["results"])


@pytest.mark.parametrize("method", ["full", "svd"])
def test_unavailable_model_returns_actionable_notes(
    api_client: TestClient, populated_session: Session, method: str
) -> None:
    for record in populated_session.scalars(select(EmbeddingRecord)):
        record.model_name = "old-model"
    populated_session.commit()
    index.invalidate()
    body = api_client.post("/search", json={"query": "Atlas", "method": method}).json()
    if method != "full":
        assert any("falling back" in note for note in body["notes"])
    assert body["results"] == []
    assert "hashing-ngram-v1-384" in " ".join(body["notes"])
    assert "re-index" in " ".join(body["notes"])


def test_explicit_settings_bind_query_encoder(populated_session: Session) -> None:
    settings = get_settings().model_copy(update={"embedding_dimension_fallback": 32})
    articles = _articles(populated_session)
    ensure_embeddings(populated_session, articles, embedder=HashingEmbedder(32))
    populated_session.commit()
    index.invalidate()
    response = search(populated_session, SearchRequest(query="Atlas", top_k=10), settings=settings)
    assert response.items
    assert len({r.article.id for r in response.items}) == len(response.items)
    assert get_embedder(settings).dimension == 32


def test_embedder_cache_tracks_fallback_dimension() -> None:
    settings = get_settings()
    first = get_embedder(settings)
    second = get_embedder(settings.model_copy(update={"embedding_dimension_fallback": 32}))
    assert first.dimension == 384
    assert second.dimension == 32
    assert second is not first


def test_latest_fit_is_selected_within_model(populated_session: Session) -> None:
    vectors = load_vectors(populated_session)
    model = get_embedder().name
    for name, fit in [(model, "compatible-fit"), ("foreign", "newer-foreign-fit")]:
        store_vectors(
            populated_session,
            vectors.article_ids,
            vectors.matrix[:, :4],
            model_name=name,
            method="svd",
            fit_version=fit,
        )
    populated_session.commit()
    assert latest_fit_version(populated_session, method="svd", model_name=model) == "compatible-fit"
    assert (
        load_vectors(populated_session, method="svd", model_name=model).fit_version
        == "compatible-fit"
    )


def test_store_vectors_preserves_other_models_with_same_fit(populated_session: Session) -> None:
    ids = [a.id for a in _articles(populated_session)]
    zeros = np.zeros((len(ids), 4), dtype=np.float32)
    for name, matrix in [("first", zeros), ("second", zeros + 1), ("first", zeros + 2)]:
        store_vectors(
            populated_session, ids, matrix, model_name=name, method="svd", fit_version="shared"
        )
    populated_session.commit()
    for name, value in [("first", 2), ("second", 1)]:
        vectors = load_vectors(
            populated_session, method="svd", fit_version="shared", model_name=name
        )
        assert len(vectors) == len(ids)
        assert np.all(vectors.matrix == value)


def test_foreign_projected_fit_falls_back_to_compatible_full(
    api_client: TestClient, populated_session: Session
) -> None:
    _foreign_vectors(populated_session, 4, "svd")
    index.invalidate()
    body = api_client.post(
        "/search", json={"query": "Atlas", "method": "svd", "dimension": 4}
    ).json()
    assert body["results"]
    assert body["method"] == "cosine:full+signals"
    assert any("falling back" in note for note in body["notes"])


@pytest.mark.parametrize(
    "artifact_state",
    [
        "valid",
        "absent",
        "missing_file",
        "foreign_model",
        "wrong_method",
        "wrong_dimension",
        "wrong_input",
        "wrong_payload_method",
        "wrong_payload_dimension",
    ],
)
def test_projected_search_checks_artifact_lineage(
    populated_session: Session,
    tmp_path: Path,
    artifact_state: str,
) -> None:
    embedder = get_embedder()
    articles = _articles(populated_session)
    matrix = embedder.encode([a.body_text for a in articles])
    projector = make_projector("gaussian_rp", 4)
    projector.fit(matrix)
    store_vectors(
        populated_session,
        [a.id for a in articles],
        projector.transform(matrix),
        model_name=embedder.name,
        method="gaussian_rp",
        fit_version="test-fit",
    )
    path = tmp_path / "projector.joblib"
    if artifact_state == "wrong_input":
        projector.fit(np.ones((4, 17), dtype=np.float32))
    if artifact_state == "wrong_payload_method":
        projector.method = "svd"
    if artifact_state == "wrong_payload_dimension":
        projector.dimension = 3
    projector.save(path)
    if artifact_state == "missing_file":
        path.unlink()
    if artifact_state != "absent":
        populated_session.add(
            ProjectionArtifact(
                method="svd" if artifact_state == "wrong_method" else "gaussian_rp",
                dimension=3 if artifact_state == "wrong_dimension" else 4,
                fit_version="test-fit",
                source_model="foreign" if artifact_state == "foreign_model" else embedder.name,
                path=str(path),
            )
        )
    populated_session.commit()
    index.invalidate()
    result = search(
        populated_session, SearchRequest(query="Atlas", method="gaussian_rp", dimension=4)
    )
    assert result.items
    assert result.method == (
        "cosine:gaussian_rp+signals" if artifact_state == "valid" else "cosine:full+signals"
    )
    assert bool(result.notes) is (artifact_state != "valid")
    if artifact_state == "valid":
        projected_query = projector.transform(embedder.encode(["Atlas"]))[0]
        scores = projector.transform(matrix) @ projected_query
        expected = dict(zip([a.id for a in articles], scores, strict=True))
        for item in result.items:
            assert item.hit.signals["cosine"] == pytest.approx(expected[item.article.id], abs=1e-6)


def test_full_query_rejects_requested_incompatible_width(populated_session: Session) -> None:
    _foreign_vectors(populated_session, 17)
    result = search(populated_session, SearchRequest(query="Atlas", dimension=17))
    assert not result.items
    assert any("re-index" in note for note in result.notes)


def test_cache_separates_model_scopes_and_filtered_growth(populated_session: Session) -> None:
    articles = _articles(populated_session)
    first_encoder = HashingEmbedder(384)
    second_encoder = HashingEmbedder(384, name="other-hashing")
    ensure_embeddings(populated_session, articles[:1], embedder=second_encoder)
    populated_session.commit()
    index.invalidate()
    first = index.get_index(populated_session, embedder=first_encoder)
    second = index.get_index(populated_session, embedder=second_encoder)
    assert first is not None and second is not None and first is not second
    assert len(first.article_ids) == len(articles)
    assert len(second.article_ids) == 1
    ensure_embeddings(populated_session, articles, embedder=second_encoder)
    populated_session.commit()
    grown = index.get_index(populated_session, embedder=second_encoder)
    assert grown is second
    assert len(grown.article_ids) == len(articles)
    assert index.get_index(populated_session, embedder=first_encoder) is first
    assert np.allclose(grown.matrix, second_encoder.encode([a.body_text for a in articles]))
    assert {row["model_name"] for row in index.describe()} == {
        first_encoder.name,
        second_encoder.name,
    }


def test_auto_backend_uses_actual_fallback_model(
    populated_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    from newstrace.representations import embedder as module

    fallback = HashingEmbedder(384)
    monkeypatch.setattr(module, "build_embedder", lambda settings: fallback)
    settings = get_settings().model_copy(
        update={"embedding_backend": "auto", "embedding_model": "unavailable-transformer"}
    )
    result = search(populated_session, SearchRequest(query="Atlas"), settings=settings)
    assert result.items
    assert not result.notes


def test_search_ui_explains_model_gap_and_keeps_lexical_search(populated_session: Session) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    for record in populated_session.scalars(select(EmbeddingRecord)):
        record.model_name = "old-model"
    populated_session.commit()
    index.invalidate()
    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    app = AppTest.from_string(
        f"import runpy\nrunpy.run_path({str(path)!r})['page_search']()",
        default_timeout=30,
    ).run()
    assert not app.exception
    assert any(
        "re-index" in item.value and "hashing-ngram-v1-384" in item.value for item in app.warning
    )
    app.text_input[0].set_value("Atlas")
    next(item for item in app.selectbox if item.label == "Method").select("bm25").run()
    assert not app.exception
    assert not app.warning
    assert any("Atlas 3" in item.value for item in app.markdown)
