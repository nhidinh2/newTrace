"""Read-only, story-bounded inspection of recorded near-duplicate links.

Resolution is iterative and memoized: long copy chains do not recurse or store
one path per report. Only direct outside-story references are fetched; their
ancestors are deliberately outside the audit's population.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.models import Article
from newstrace.stories import StoryArticles
from newstrace.utils import ensure_utc

LinkStatus = Literal[
    "not_marked_duplicate", "resolved", "outside_story", "missing_parent", "cycle", "unflagged_link"
]

PROVENANCE_NOTE = (
    "Links are stored near-duplicate detections, not proof of authorship, syndication direction, "
    "source independence or truth. A resolved reference is a report not marked as a copy, not "
    "a verified original. Scores are detector similarities, not calibrated probabilities. "
    "Resolution stops at the story boundary; outside references are context only."
)


class ProvenanceArticle(BaseModel):
    id: int
    title: str
    url: str
    source_domain: str
    published_at: datetime | None
    in_story: bool
    is_near_duplicate: bool
    duplicate_of_article_id: int | None
    duplicate_reason: str | None
    duplicate_similarity: float | None


class ProvenanceEntry(BaseModel):
    article_id: int
    status: LinkStatus
    reference_article_id: int | None = None
    # Defined only when a reference is resolved; unresolved routes have no
    # meaningful finite distance to a known non-copy report.
    link_count: int | None = None


class CopyFamily(BaseModel):
    reference_article_id: int
    copy_count: int


class StoryProvenance(BaseModel):
    story_id: int
    article_count: int
    marked_copy_count: int
    resolved_copy_count: int
    unresolved_copy_count: int
    articles: list[ProvenanceArticle] = Field(default_factory=list)
    entries: list[ProvenanceEntry] = Field(default_factory=list)
    families: list[CopyFamily] = Field(default_factory=list)
    note: str = PROVENANCE_NOTE


def _snapshot(article: Article, *, in_story: bool) -> ProvenanceArticle:
    return ProvenanceArticle(
        id=article.id,
        title=article.title,
        url=article.url,
        source_domain=article.source_domain,
        published_at=ensure_utc(article.published_at),
        in_story=in_story,
        is_near_duplicate=bool(article.is_near_duplicate),
        duplicate_of_article_id=article.duplicate_of_article_id,
        duplicate_reason=article.duplicate_reason,
        duplicate_similarity=article.duplicate_similarity,
    )


def story_provenance(session: Session, bundle: StoryArticles) -> StoryProvenance:
    """Audit all story reports without hydrating relationships or changing data.

    Additional database reads are ceil(unique outside parents / 400), never one
    query per report or chain step. Entries and snapshots are ordered by ID.
    """
    local = {article.id: article for article in bundle.articles}
    outside_ids = sorted(
        {
            article.duplicate_of_article_id
            for article in local.values()
            if article.duplicate_of_article_id is not None
            and article.duplicate_of_article_id not in local
        }
    )
    outside: dict[int, Article] = {}
    for start in range(0, len(outside_ids), 400):
        rows = session.scalars(
            select(Article).where(Article.id.in_(outside_ids[start : start + 400]))
        )
        outside.update((article.id, article) for article in rows)

    resolved: dict[int, ProvenanceEntry] = {}
    for start_id in sorted(local):
        path: list[int] = []
        visiting: set[int] = set()
        current = start_id
        while current not in resolved:
            article = local[current]
            parent = article.duplicate_of_article_id
            if current in visiting:
                terminal = ProvenanceEntry(article_id=current, status="cycle")
                break
            visiting.add(current)
            if not article.is_near_duplicate:
                terminal = ProvenanceEntry(
                    article_id=current,
                    status="unflagged_link" if parent is not None else "not_marked_duplicate",
                    reference_article_id=current if parent is None else None,
                    link_count=0 if parent is None else None,
                )
                resolved[current] = terminal
                break
            path.append(current)
            if parent not in local:
                terminal = ProvenanceEntry(
                    article_id=current,
                    status="outside_story" if parent in outside else "missing_parent",
                )
                break
            current = parent
        else:
            terminal = resolved[current]

        for article_id in reversed(path):
            is_resolved = terminal.status in ("resolved", "not_marked_duplicate")
            terminal = ProvenanceEntry(
                article_id=article_id,
                status="resolved" if is_resolved else terminal.status,
                reference_article_id=terminal.reference_article_id if is_resolved else None,
                link_count=(terminal.link_count + 1) if terminal.link_count is not None else None,
            )
            resolved[article_id] = terminal

    entries = [resolved[article_id] for article_id in sorted(local)]
    copies = sum(bool(article.is_near_duplicate) for article in local.values())
    resolved_copies = sum(entry.status == "resolved" for entry in entries)
    families = Counter(
        entry.reference_article_id
        for entry in entries
        if entry.status == "resolved" and entry.reference_article_id is not None
    )
    return StoryProvenance(
        story_id=bundle.story.id,
        article_count=len(local),
        marked_copy_count=copies,
        resolved_copy_count=resolved_copies,
        unresolved_copy_count=copies - resolved_copies,
        articles=[_snapshot(local[i], in_story=True) for i in sorted(local)]
        + [_snapshot(outside[i], in_story=False) for i in sorted(outside)],
        entries=entries,
        families=[
            CopyFamily(reference_article_id=article_id, copy_count=count)
            for article_id, count in sorted(families.items(), key=lambda item: (-item[1], item[0]))
        ],
    )


@dataclass
class ProvenancePath:
    article_ids: list[int]
    stop: Literal[
        "reference", "outside_story", "missing_parent", "cycle", "unflagged_link", "limit"
    ]
    next_article_id: int | None = None


def trace_copy_path(
    audit: StoryProvenance, article_id: int, *, max_nodes: int = 25
) -> ProvenancePath:
    """Return one bounded inspection path, including a known outside endpoint."""
    if max_nodes < 1:
        raise ValueError("max_nodes must be positive")
    nodes = {article.id: article for article in audit.articles}
    if article_id not in {entry.article_id for entry in audit.entries}:
        raise ValueError("article is not in the audited story")
    path: list[int] = []
    seen: set[int] = set()
    current: int | None = article_id
    while True:
        if current is None or current not in nodes:
            return ProvenancePath(path, "missing_parent", current)
        if current in seen:
            return ProvenancePath(path, "cycle", current)
        if len(path) == max_nodes:
            return ProvenancePath(path, "limit", current)
        article = nodes[current]
        seen.add(current)
        path.append(current)
        if not article.in_story:
            return ProvenancePath(path, "outside_story")
        if not article.is_near_duplicate:
            return ProvenancePath(
                path,
                "unflagged_link" if article.duplicate_of_article_id is not None else "reference",
            )
        current = article.duplicate_of_article_id
