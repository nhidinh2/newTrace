"""Aggregate embedding inventory without hydrating articles, vectors or projectors."""

from __future__ import annotations

from sqlalchemy import case, false, func, select, true
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.embedder import Embedder
from newstrace.schemas import (
    EmbeddingCoverageResponse,
    EmbeddingCoverageTotals,
    EmbeddingRepresentationCoverage,
)


def embedding_coverage(
    session: Session, *, embedder: Embedder, limit: int = 25, offset: int = 0
) -> EmbeddingCoverageResponse:
    """Describe one actual encoder and a bounded page of the entire inventory.

    Newest-fit selection follows the model/dimension-scoped full-vector policy;
    it does not silently substitute older fits when the newest is incomplete.
    EXISTS counts each article once despite multiple fits, models or methods.
    Three SELECTs return only aggregates/metadata, independent of corpus size.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("limit must be an integer between 1 and 200")
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset < 2**63:
        raise ValueError("offset must be a nonnegative SQLite integer")

    full_match = (
        (EmbeddingRecord.method == "full")
        & (EmbeddingRecord.model_name == embedder.name)
        & (EmbeddingRecord.dimension == embedder.dimension)
    )
    fit = session.scalar(
        select(EmbeddingRecord.fit_version)
        .where(full_match)
        .order_by(EmbeddingRecord.id.desc())
        .limit(1)
    )
    sized = (EmbeddingRecord.dimension > 0) & (
        func.length(EmbeddingRecord.vector_blob) == EmbeddingRecord.dimension * 4
    )
    matching = (
        select(EmbeddingRecord.id)
        .where(
            EmbeddingRecord.article_id == Article.id,
            full_match,
            EmbeddingRecord.fit_version == fit,
            sized,
        )
        .exists()
    )
    any_record = select(EmbeddingRecord.id).where(EmbeddingRecord.article_id == Article.id).exists()
    population = select(
        Article.id,
        Article.is_near_duplicate.label("duplicate"),
        matching.label("matching"),
        any_record.label("has_record"),
    ).subquery()

    def count_if(condition: ColumnElement[bool]) -> ColumnElement[int]:
        return func.coalesce(func.sum(case((condition, 1), else_=0)), 0)

    count = func.count(population.c.id)
    matching_count = count_if(population.c.matching)
    no_vector_count = count_if(~population.c.has_record)
    article_totals = select(
        count.label("article_count"),
        count_if(population.c.duplicate).label("duplicate_count"),
        matching_count.label("matching_full_count"),
        count_if(population.c.matching & population.c.duplicate).label("matching_duplicate_count"),
        (count - matching_count).label("missing_full_count"),
        (count - matching_count - no_vector_count).label("uncovered_with_records_count"),
        no_vector_count.label("no_vector_count"),
    ).subquery()
    groups = (
        select(
            EmbeddingRecord.model_name,
            EmbeddingRecord.method,
            EmbeddingRecord.dimension,
            EmbeddingRecord.fit_version,
            func.count(EmbeddingRecord.id).label("article_count"),
            # NULL payloads must fail the check, not vanish through SQL NULL logic.
            count_if(~func.coalesce(sized, false())).label("invalid_size_count"),
        )
        .join(Article, Article.id == EmbeddingRecord.article_id)
        .group_by(
            EmbeddingRecord.model_name,
            EmbeddingRecord.method,
            EmbeddingRecord.dimension,
            EmbeddingRecord.fit_version,
        )
        .subquery()
    )
    inventory_totals = select(
        func.count().label("representation_count"),
        func.coalesce(func.sum(groups.c.article_count), 0).label("stored_vector_count"),
    ).subquery()
    totals = dict(
        session.execute(
            select(article_totals, inventory_totals).select_from(
                article_totals.join(inventory_totals, true())
            )
        )
        .mappings()
        .one()
    )
    rows = session.execute(
        select(groups)
        .order_by(
            groups.c.model_name,
            groups.c.method,
            groups.c.dimension,
            groups.c.fit_version,
        )
        .offset(offset)
        .limit(limit)
    ).mappings()
    return EmbeddingCoverageResponse(
        model_name=embedder.name,
        dimension=embedder.dimension,
        full_fit_version=fit,
        totals=EmbeddingCoverageTotals.model_validate(totals),
        representation_count=totals["representation_count"],
        representations=[EmbeddingRepresentationCoverage.model_validate(dict(row)) for row in rows],
        limit=limit,
        offset=offset,
    )
