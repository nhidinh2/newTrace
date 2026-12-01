"""Bounded, aggregate-only audit of the stored article population."""

from __future__ import annotations

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from newstrace.models import Article, ClusterMembership
from newstrace.schemas import (
    CorpusCoverageResponse,
    CorpusCoverageTotals,
    SourceCoverage,
)


def corpus_coverage(
    session: Session, *, limit: int = 25, offset: int = 0
) -> CorpusCoverageResponse:
    """Count each article once, even when it belongs to multiple stories.

    Source keys are lowercased and space-trimmed; empty keys share one unknown
    group. This is a read-only grouping, never a change to stored provenance.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError("limit must be an integer between 1 and 200")
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset < 2**63:
        raise ValueError("offset must be a nonnegative SQLite integer")
    assigned = (
        select(ClusterMembership.id).where(ClusterMembership.article_id == Article.id).exists()
    )
    # One row per article. EXISTS avoids a membership join multiplying counts.
    population = select(
        Article.id,
        func.nullif(func.lower(func.trim(Article.source_domain)), "").label("domain"),
        Article.published_at,
        Article.is_near_duplicate,
        assigned.label("assigned"),
    ).subquery()
    count = func.count(population.c.id)
    duplicate = func.coalesce(func.sum(case((population.c.is_near_duplicate, 1), else_=0)), 0)
    dated = func.count(population.c.published_at)
    clustered = func.coalesce(func.sum(case((population.c.assigned, 1), else_=0)), 0)
    counters = [
        count.label("article_count"),
        duplicate.label("duplicate_count"),
        (count - duplicate).label("non_duplicate_count"),
        dated.label("dated_count"),
        (count - dated).label("undated_count"),
        clustered.label("clustered_count"),
        (count - clustered).label("unclustered_count"),
    ]
    totals = CorpusCoverageTotals.model_validate(
        dict(
            session.execute(
                select(
                    *counters,
                    func.count(func.distinct(population.c.domain)).label("known_domain_count"),
                    (count - func.count(population.c.domain)).label("unknown_domain_article_count"),
                )
            )
            .mappings()
            .one()
        )
    )
    sources = session.execute(
        select(population.c.domain.label("source_domain"), *counters)
        .group_by(population.c.domain)
        .order_by(count.desc(), population.c.domain.asc().nulls_last())
        .offset(offset)
        .limit(limit)
    ).mappings()
    return CorpusCoverageResponse(
        totals=totals,
        source_group_count=totals.known_domain_count + int(totals.unknown_domain_article_count > 0),
        sources=[SourceCoverage.model_validate(dict(row)) for row in sources],
        limit=limit,
        offset=offset,
    )
