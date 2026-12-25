"""Health and system-status endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from newstrace import __version__
from newstrace.config import get_llm_settings, get_settings
from newstrace.coverage import corpus_coverage
from newstrace.db import get_db
from newstrace.ingestion.feed_audit import saved_rss_feed_audit
from newstrace.ingestion.pipeline import latest_run
from newstrace.models import Article, StoryCluster
from newstrace.representations.embedder import detect_device, get_embedder
from newstrace.representations.registry import available_representations
from newstrace.retrieval import fulltext
from newstrace.retrieval.index import cache_stats, describe
from newstrace.schemas import CorpusCoverageResponse, HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health(session: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    llm = get_llm_settings()
    embedder = get_embedder(settings)
    run = latest_run(session)
    article_count = int(session.execute(select(func.count(Article.id))).scalar_one())
    duplicate_count = int(
        session.execute(
            select(func.count(Article.id)).where(Article.is_near_duplicate.is_(True))
        ).scalar_one()
    )
    story_count = int(session.execute(select(func.count(StoryCluster.id))).scalar_one())
    return HealthResponse(
        status="ok",
        version=__version__,
        environment=settings.env,
        database=settings.database_url,
        embedding_model=embedder.name,
        embedding_backend=settings.embedding_backend,
        embedding_dimension=embedder.dimension,
        device=detect_device(),
        llm_provider=llm.llm_provider,
        article_count=article_count,
        story_count=story_count,
        duplicate_count=duplicate_count,
        last_ingestion_run=(
            {
                "id": run.id,
                "source": run.source,
                "status": run.status,
                "started_at": run.started_at.isoformat() if run.started_at else None,
                "fetched": run.fetched_count,
                "inserted": run.inserted_count,
                "duplicates": run.duplicate_count,
                "failures": run.failure_count,
                "rss_feed_audit": (
                    audit.model_dump() if (audit := saved_rss_feed_audit(run.config)) else None
                ),
            }
            if run
            else None
        ),
        representations=available_representations(session),
        retrieval_cache={**cache_stats(), "resident": describe()},
        full_text_index=fulltext.available(session),
    )


@router.get("/health/coverage", response_model=CorpusCoverageResponse)
def coverage(
    session: Session = Depends(get_db),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=2**63 - 1),
) -> CorpusCoverageResponse:
    return corpus_coverage(session, limit=limit, offset=offset)
