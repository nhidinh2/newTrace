"""Deterministic human-review candidates, scored against one-article stories.

This is a pair proxy, not a replay of changing multi-article centroids. It reads
stored full embeddings without constructing an encoder or changing the database.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.clustering.online import OnlineClusterer, combined_score
from newstrace.config import Settings
from newstrace.models import Article, EmbeddingRecord, StoryCluster
from newstrace.representations.embedder import cache_key, from_blob
from newstrace.representations.registry import FULL_FIT_VERSION
from newstrace.utils import ensure_utc, utcnow


@dataclass(frozen=True)
class ReviewPair:
    article_a_id: int
    article_b_id: int
    score: float
    cosine: float
    title_overlap: float
    entity_overlap: float
    gap_days: float
    distance: float


@dataclass
class LabelQueue:
    pairs: list[ReviewPair]
    articles: dict[int, Article]
    audit: dict[str, Any]


def validate_options(limit: int, band: float) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    if not math.isfinite(band) or band < 0:
        raise ValueError("band must be finite and nonnegative")


def build_label_queue(
    session: Session,
    *,
    settings: Settings,
    limit: int = 60,
    band: float = 0.12,
    model_name: str | None = None,
) -> LabelQueue:
    """Keep the nearest ``limit`` eligible pairs, with O(limit) pair storage.

    Require a single stored model/dimension and current text cache keys. Missing
    embeddings and undated originals are counted and excluded. Dated pairs must
    share a compatible topic and be within the inclusive clustering time window.
    Ties use ascending article IDs, before scores are rounded for CSV display.
    """
    validate_options(limit, band)
    if settings.cluster_window_hours < 0:
        raise ValueError("cluster window must be nonnegative")
    articles = {
        a.id: a
        for a in session.scalars(
            select(Article).where(Article.is_near_duplicate.is_(False)).order_by(Article.id)
        )
    }
    statement = (
        select(EmbeddingRecord)
        .join(Article)
        .where(
            Article.is_near_duplicate.is_(False),
            EmbeddingRecord.method == "full",
            EmbeddingRecord.fit_version == FULL_FIT_VERSION,
        )
        .order_by(EmbeddingRecord.article_id, EmbeddingRecord.id)
    )
    if model_name is not None:
        statement = statement.where(EmbeddingRecord.model_name == model_name)
    records = list(session.scalars(statement))
    lineages = {(r.model_name, r.dimension) for r in records}
    if not lineages:
        raise ValueError("No full embeddings found for this model; index articles first")
    if len(lineages) != 1:
        raise ValueError(
            "Ambiguous full embeddings: select one model with --model; "
            "conflicting dimensions within a model require rebuilding embeddings"
        )
    model, dimension = next(iter(lineages))
    threshold = (
        settings.cluster_threshold_hashing
        if model.startswith("hashing")
        else settings.cluster_threshold
    )
    weights = (
        threshold,
        settings.cluster_title_overlap_weight,
        settings.cluster_entity_overlap_weight,
        settings.cluster_time_gap_weight,
    )
    if not all(math.isfinite(w) for w in weights):
        raise ValueError("clustering threshold and weights must be finite")
    by_id: dict[int, EmbeddingRecord] = {}
    for record in records:
        if record.article_id in by_id:
            raise ValueError(
                f"Multiple embeddings for article {record.article_id}; rebuild embeddings"
            )
        expected = cache_key(
            articles[record.article_id].body_text, model, settings.preprocessing_version
        )
        if record.cache_key != expected:
            raise ValueError(
                f"Stale embedding for article {record.article_id}; rebuild full embeddings "
                "for the current text and preprocessing version"
            )
        by_id[record.article_id] = record

    # Validate even undated records; corrupt input cannot masquerade as a usable
    # lineage simply because a selection rule happens to exclude it today.
    vectors = {}
    for aid, record in by_id.items():
        if dimension <= 0 or not record.vector_blob or len(record.vector_blob) != 4 * dimension:
            raise ValueError(f"Invalid embedding shape for article {aid}")
        vector = from_blob(record.vector_blob, dimension)
        if not np.isfinite(vector).all():
            raise ValueError(f"Nonfinite embedding for article {aid}")
        vectors[aid] = vector

    dated: list[tuple[datetime, int]] = []
    for aid in by_id:
        when = ensure_utc(articles[aid].published_at)
        if when is not None:
            dated.append((when, aid))
    dated.sort()
    clusterer = OnlineClusterer(session, settings=settings, threshold=threshold)
    features = {aid: clusterer.article_features(articles[aid]) for _, aid in dated}
    proxies = {
        aid: StoryCluster(
            id=aid,
            centroid_blob=by_id[aid].vector_blob,
            centroid_dimension=dimension,
            first_published_at=when,
            last_published_at=when,
            extra={"title_tokens": sorted(features[aid][0]), "entities": sorted(features[aid][1])},
        )
        for when, aid in dated
    }
    heap: list[tuple[float, int, int, ReviewPair]] = []
    scored = in_band = peak = 0
    for i, (when, aid) in enumerate(dated):
        a = articles[aid]
        # Index iteration avoids materializing a growing suffix for every row.
        for j in range(i + 1, len(dated)):
            other_time, bid = dated[j]
            if (other_time - when).total_seconds() > settings.cluster_window_hours * 3600:
                break
            b = articles[bid]
            # Match candidate_clusters for the later (incoming) article.
            if b.topic and a.topic not in (None, b.topic):
                continue
            cosine, title, entities, gap = clusterer.signals(
                b, vectors[bid], proxies[aid], features=features[bid]
            )
            score = combined_score(
                cosine,
                title,
                entities,
                gap_days=gap,
                title_weight=clusterer.title_weight,
                entity_weight=clusterer.entity_weight,
                time_weight=clusterer.time_weight,
            )
            scored += 1
            distance = abs(score - threshold)
            if distance > band:
                continue
            in_band += 1
            first, second = sorted((aid, bid))
            pair = ReviewPair(first, second, score, cosine, title, entities, gap, distance)
            entry = (-distance, -first, -second, pair)
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif entry[:3] > heap[0][:3]:
                heapq.heapreplace(heap, entry)
            peak = max(peak, len(heap))
    pairs = sorted(
        (entry[3] for entry in heap), key=lambda p: (p.distance, p.article_a_id, p.article_b_id)
    )
    return LabelQueue(
        pairs,
        articles,
        {
            "schema_version": 1,
            "generated_at": utcnow().isoformat(),
            "scoring": "online_clusterer_single_article_proxy",
            "model_name": model,
            "dimension": dimension,
            "fit_version": FULL_FIT_VERSION,
            "preprocessing_version": settings.preprocessing_version,
            "threshold": threshold,
            "band": band,
            "limit": limit,
            "window_hours": settings.cluster_window_hours,
            "title_weight": clusterer.title_weight,
            "entity_weight": clusterer.entity_weight,
            "time_weight": clusterer.time_weight,
            "original_articles": len(articles),
            "missing_embeddings": len(articles) - len(by_id),
            "undated_embedded_articles": len(by_id) - len(dated),
            "eligible_articles": len(dated),
            "pairs_scored": scored,
            "pairs_in_band": in_band,
            "pairs_selected": len(pairs),
            "peak_retained_pairs": peak,
            "pairs": [asdict(pair) for pair in pairs],
            "notes": [
                "Pair scores use a one-article story, not the evolving multi-article centroid.",
                "Only dated originals with selected current embeddings are eligible.",
                "Boundary sampling is not representative; it cannot estimate corpus-wide accuracy.",
                "Blank same_story fields require human review; no labels are inferred.",
            ],
        },
    )
