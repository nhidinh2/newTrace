"""Append missing full vectors without replaying story assignment or claims."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from newstrace.config import Settings, get_settings
from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.embedder import Embedder, cache_key, get_embedder, to_blob
from newstrace.representations.registry import FULL_FIT_VERSION


@dataclass
class BackfillResult:
    model_name: str
    dimension: int
    fit_version: str
    dry_run: bool
    preprocessing_version: str
    through_id: int
    last_article_id: int
    scanned: int = 0
    already_present: int = 0
    missing: int = 0
    written: int = 0
    batches: int = 0
    complete: bool = False

    def as_dict(self) -> dict[str, str | int | bool]:
        return asdict(self)


class BackfillError(RuntimeError):
    """A failed batch, with the last successfully committed checkpoint."""

    def __init__(self, result: BackfillResult) -> None:
        super().__init__("Backfill batch failed; earlier batches are retained. See checkpoint.")
        self.result = result


def backfill_embeddings(
    session_factory: Callable[[], Session],
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    batch_size: int = 100,
    max_articles: int | None = None,
    after_id: int = 0,
    through_id: int | None = None,
    fit_version: str | None = None,
    dry_run: bool = False,
) -> BackfillResult:
    """Scan an ID window, append absent rows, commit each batch independently.

    Existing records (including stale or damaged ones) are never overwritten.
    A fresh session per batch bounds retained article/vector objects. The
    caller must supply dedicated sessions, not a shared application transaction.
    """
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or not 1 <= batch_size <= 400
    ):
        raise ValueError("batch_size must be an integer between 1 and 400")
    for name, value, minimum in (
        ("max_articles", max_articles, 1),
        ("after_id", after_id, 0),
        ("through_id", through_id, 0),
    ):
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not minimum <= value <= 2**63 - 1
        ):
            raise ValueError(f"{name} must be an integer between {minimum} and 2^63 - 1")
    if through_id is not None and through_id < after_id:
        raise ValueError("through_id must be at least after_id")
    if fit_version is not None and (not fit_version.strip() or len(fit_version) > 64):
        raise ValueError("fit_version must contain 1 to 64 characters")

    settings = settings or get_settings()
    embedder = embedder or get_embedder(settings)
    model, dimension = embedder.name, embedder.dimension
    if (
        not model
        or len(model) > 255
        or isinstance(dimension, bool)
        or not isinstance(dimension, int)
        or dimension <= 0
    ):
        raise ValueError("The actual encoder must report a model name and positive dimension")

    matching = (
        EmbeddingRecord.method == "full",
        EmbeddingRecord.model_name == model,
        EmbeddingRecord.dimension == dimension,
    )
    with session_factory() as session:
        if fit_version is None:
            fit_version = (
                session.scalar(
                    select(EmbeddingRecord.fit_version)
                    .where(*matching)
                    .order_by(EmbeddingRecord.id.desc())
                    .limit(1)
                )
                or FULL_FIT_VERSION
            )
        elif (
            fit_version != FULL_FIT_VERSION
            and session.scalar(
                select(EmbeddingRecord.id)
                .where(*matching, EmbeddingRecord.fit_version == fit_version)
                .limit(1)
            )
            is None
        ):
            raise ValueError("fit_version must already exist for the actual encoder")
        if through_id is None:
            through_id = max(after_id, session.scalar(select(func.max(Article.id))) or 0)

    result = BackfillResult(
        model_name=model,
        dimension=dimension,
        fit_version=fit_version,
        dry_run=dry_run,
        preprocessing_version=settings.preprocessing_version,
        through_id=through_id,
        last_article_id=after_id,
    )
    while max_articles is None or result.scanned < max_articles:
        limit = batch_size
        if max_articles is not None:
            limit = min(limit, max_articles - result.scanned)
        try:
            with session_factory() as session, session.begin():
                articles = list(
                    session.scalars(
                        select(Article)
                        .where(Article.id > result.last_article_id, Article.id <= through_id)
                        .order_by(Article.id)
                        .limit(limit)
                    )
                )
                if not articles:
                    result.complete = True
                    break
                existing = set(
                    session.scalars(
                        select(EmbeddingRecord.article_id).where(
                            *matching,
                            EmbeddingRecord.fit_version == fit_version,
                            EmbeddingRecord.article_id.in_([a.id for a in articles]),
                        )
                    )
                )
                pending = [a for a in articles if a.id not in existing]
                if pending and not dry_run:
                    texts = [a.body_text for a in pending]
                    vectors = np.asarray(embedder.encode(texts), dtype=np.float32)
                    if (
                        vectors.shape != (len(pending), dimension)
                        or not np.isfinite(vectors).all()
                        or (embedder.name, embedder.dimension) != (model, dimension)
                    ):
                        raise ValueError("Encoder returned invalid vectors or changed identity")
                    for article, text, vector in zip(pending, texts, vectors, strict=True):
                        session.add(
                            EmbeddingRecord(
                                article_id=article.id,
                                model_name=model,
                                dimension=dimension,
                                method="full",
                                fit_version=fit_version,
                                cache_key=cache_key(text, model, settings.preprocessing_version),
                                vector_blob=to_blob(vector),
                            )
                        )
                last_id = articles[-1].id
                scanned, missing = len(articles), len(pending)
                # Flush and commit must succeed before the checkpoint advances.
            result.scanned += scanned
            result.already_present += len(existing)
            result.missing += missing
            result.written += missing if not dry_run else 0
            result.batches += 1
            result.last_article_id = last_id
            if missing and not dry_run:
                from newstrace.retrieval.index import invalidate

                invalidate("full")
        except Exception as exc:
            raise BackfillError(result) from exc

    # Sparse/deleted IDs and a limit exactly at the end must still say complete.
    try:
        with session_factory() as session:
            result.complete = (
                session.scalar(
                    select(Article.id)
                    .where(Article.id > result.last_article_id, Article.id <= through_id)
                    .limit(1)
                )
                is None
            )
    except Exception as exc:
        raise BackfillError(result) from exc
    return result
