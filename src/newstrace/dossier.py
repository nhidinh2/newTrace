"""Portable exports of recorded story evidence; no extraction or inference."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime
from typing import Literal
from urllib.parse import quote, urlsplit

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace import __version__
from newstrace.api.serializers import article_to_schema
from newstrace.models import Article, Claim, ClaimEvidence
from newstrace.schemas import ArticleResponse
from newstrace.stories import StoryArticles, publication_time_or_last
from newstrace.utils import ensure_utc

NOTES = (
    "NewsTrace is not a fact checker. Repetition and stored stance labels do not establish truth "
    "or publisher reliability.",
    "Distinct non-copy domains are a proxy for source diversity, not verified editorial "
    "independence. Marked copies are excluded from that count; undetected copying may remain.",
    "Publication order reflects timestamps in this dataset, not proof of original reporting. "
    "Missing timestamps remain unknown.",
    "Claims, excerpts, offsets, stances and confidence values are exported as stored, without "
    "re-extraction or contradiction inference. Confidence is heuristic, "
    "not a probability of truth. "
    "Offsets refer to extraction-time text and may not match a publisher's current page.",
    "All current story reports and stored claims are included, regardless of interface filters "
    "or display caps. Referenced reports outside the story and missing articles are labelled. "
    "Copy-parent links are recorded IDs; their chains are not resolved here.",
    "This is a live database export, not an atomic snapshot, publisher archive, or full-text "
    "backup. It contains available article excerpts and stored evidence passages. JSON preserves "
    "stored text and URLs; Markdown escapes text and links only HTTP(S) sources. No models or "
    "network services are invoked and no database records are changed.",
)


class DossierArticle(ArticleResponse):
    in_story: bool
    duplicate_reason: str | None
    duplicate_similarity: float | None


class DossierEvidence(BaseModel):
    id: int
    article_id: int
    source_status: Literal["in_story", "outside_story", "missing_article"]
    excerpt: str
    excerpt_start: int | None
    excerpt_end: int | None
    stance: str
    confidence: float


class DossierClaim(BaseModel):
    id: int
    normalized_claim: str
    subject: str | None
    predicate: str | None
    object: str | None
    event_time: datetime | None
    extraction_method: str
    confidence: float
    evidence: list[DossierEvidence]


class DossierStory(BaseModel):
    id: int
    display_title: str
    topic: str | None
    article_count: int
    non_copy_article_count: int
    marked_copy_count: int
    distinct_non_copy_domains: list[str]
    undated_article_count: int


class StoryDossier(BaseModel):
    schema_version: Literal["newstrace.story-dossier.v1"] = "newstrace.story-dossier.v1"
    application_version: str = __version__
    exported_at: datetime
    story: DossierStory
    articles: list[DossierArticle]
    claims: list[DossierClaim]
    notes: list[str]


def build_dossier(
    session: Session, bundle: StoryArticles, *, exported_at: datetime | None = None
) -> StoryDossier:
    """Read all claims/evidence in two SELECTs without per-claim queries or ID lists.

    The caller loads the bundle (two additional SELECTs in a cold session). Do not
    reuse a bundle across sessions or writes. Result size grows with story evidence.
    """
    story_id = bundle.story.id
    claims = list(
        session.scalars(select(Claim).where(Claim.story_cluster_id == story_id).order_by(Claim.id))
    )
    rows = session.execute(
        select(ClaimEvidence, Article)
        .join(Claim, Claim.id == ClaimEvidence.claim_id)
        .outerjoin(Article, Article.id == ClaimEvidence.article_id)
        .where(Claim.story_cluster_id == story_id)
        .order_by(ClaimEvidence.claim_id, ClaimEvidence.id)
    )
    in_story = {article.id for article in bundle.articles}
    articles = {article.id: article for article in bundle.articles}
    evidence: dict[int, list[DossierEvidence]] = {}
    for ev, article in rows:
        if article is not None:
            articles[article.id] = article
        status: Literal["in_story", "outside_story", "missing_article"] = "missing_article"
        if article is not None:
            status = "in_story" if article.id in in_story else "outside_story"
        evidence.setdefault(ev.claim_id, []).append(
            DossierEvidence(
                id=ev.id,
                article_id=ev.article_id,
                source_status=status,
                excerpt=ev.excerpt,
                excerpt_start=ev.excerpt_start,
                excerpt_end=ev.excerpt_end,
                stance=ev.stance,
                confidence=ev.confidence,
            )
        )
    return StoryDossier(
        exported_at=ensure_utc(exported_at) or datetime.now(UTC),
        story=DossierStory(
            id=story_id,
            display_title=bundle.story.display_title,
            topic=bundle.story.topic,
            article_count=len(bundle.articles),
            non_copy_article_count=len(bundle.independent),
            marked_copy_count=len(bundle.duplicates),
            distinct_non_copy_domains=bundle.independent_domains,
            undated_article_count=sum(a.published_at is None for a in bundle.articles),
        ),
        articles=[
            DossierArticle(
                **article_to_schema(article).model_dump(),
                in_story=article.id in in_story,
                duplicate_reason=article.duplicate_reason,
                duplicate_similarity=article.duplicate_similarity,
            )
            for article in sorted(
                articles.values(),
                key=lambda a: (a.id not in in_story, publication_time_or_last(a), a.id),
            )
        ],
        claims=[
            DossierClaim(
                id=claim.id,
                normalized_claim=claim.normalized_claim,
                subject=claim.subject,
                predicate=claim.predicate,
                object=claim.object,
                event_time=ensure_utc(claim.event_time),
                extraction_method=claim.extraction_method,
                confidence=claim.confidence,
                evidence=evidence.get(claim.id, []),
            )
            for claim in claims
        ],
        notes=list(NOTES),
    )


def dossier_json(dossier: StoryDossier) -> str:
    return dossier.model_dump_json(indent=2) + "\n"


def _text(value: str) -> str:
    """Keep untrusted stored prose in one literal Markdown text span."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|>~\-])", r"\\\1", html.escape(" ".join(value.split())))


def _link(url: str) -> str:
    try:
        parsed = urlsplit(url)
        safe = parsed.scheme.lower() in {"https", "http"} and bool(parsed.netloc)
    except ValueError:
        safe = False
    if not safe or any(ord(char) < 33 for char in url):
        return f"Source URL (not linked): {_text(url)}"
    destination = quote(url, safe=":/?#@!$&'*,;=+%-._~")
    return f"[Open source](<{destination}>)"


def _stamp(value: datetime | None) -> str:
    return value.isoformat() if value else "unknown"


def dossier_markdown(dossier: StoryDossier) -> str:
    """Render a readable companion; JSON retains all structured/raw fields."""
    story = dossier.story
    lines = [
        f"# {_text(story.display_title)}",
        "",
        f"Story {story.id} · exported {_stamp(dossier.exported_at)}",
        f"Schema: {dossier.schema_version} · NewsTrace {dossier.application_version}",
        "",
        f"{story.article_count} story reports · "
        f"{story.non_copy_article_count} not marked as copies · "
        f"{story.marked_copy_count} marked copies · "
        f"{len(story.distinct_non_copy_domains)} distinct non-copy domains · "
        f"{story.undated_article_count} undated reports",
        "",
        "## Interpretation and scope",
        "",
        *[f"- {note}" for note in dossier.notes],
        "",
        "## Source inventory",
        "",
    ]
    if not dossier.articles:
        lines.extend(["No reports in this story.", ""])
    articles = {article.id: article for article in dossier.articles}
    for article in dossier.articles:
        lines.extend(
            [
                f"### Report {article.id}: {_text(article.title)}",
                "",
                f"{_text(article.source_domain or 'Unknown domain')} · "
                f"{'in story' if article.in_story else 'outside story; evidence reference only'} · "
                f"{'marked copy' if article.is_near_duplicate else 'not marked as a copy'}",
                f"Published: {_stamp(article.published_at)} · "
                f"Retrieved: {_stamp(article.retrieved_at)}",
                _link(article.url),
                "",
            ]
        )
        if article.is_near_duplicate or article.duplicate_of_article_id is not None:
            lines.extend(
                [
                    f"Recorded copy parent: {article.duplicate_of_article_id or 'unset'} · "
                    f"rule: {_text(article.duplicate_reason or 'unknown')} · "
                    f"similarity: {article.duplicate_similarity}",
                    "",
                ]
            )
        if article.excerpt:
            lines.extend([f"> {_text(article.excerpt)}", ""])
    lines.extend(["## Stored claims and evidence", ""])
    if not dossier.claims:
        lines.extend(
            ["No stored claims. This does not establish absence of claims in reporting.", ""]
        )
    for claim in dossier.claims:
        lines.extend(
            [
                f"### Claim {claim.id}",
                "",
                _text(claim.normalized_claim),
                "",
                f"Extraction: {_text(claim.extraction_method)} · "
                f"stored heuristic confidence: {claim.confidence} · "
                f"event time: {_stamp(claim.event_time)}",
                "",
            ]
        )
        if not claim.evidence:
            lines.extend(["No stored evidence rows for this claim.", ""])
        for ev in claim.evidence:
            source_article = articles.get(ev.article_id)
            source = (
                _text(source_article.source_domain or "Unknown domain")
                if source_article
                else "Missing article"
            )
            copy = " · marked copy" if source_article and source_article.is_near_duplicate else ""
            lines.extend(
                [
                    f"- Evidence {ev.id} · report {ev.article_id} · {source}{copy} · "
                    f"{ev.source_status.replace('_', ' ')} · "
                    f"stored stance: {_text(ev.stance)} · heuristic confidence: {ev.confidence}",
                    f"  - Extraction-time offsets: {ev.excerpt_start}–{ev.excerpt_end}",
                    f"  - Passage: {_text(ev.excerpt)}",
                    f"  - {_link(source_article.url)}"
                    if source_article
                    else "  - Source link unavailable.",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
