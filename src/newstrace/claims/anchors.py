"""Read-only inspection of stored excerpts at current extraction coordinates."""

from __future__ import annotations

from collections.abc import Sequence

from newstrace.models import Claim, ClaimEvidence
from newstrace.schemas import (
    EvidenceAnchorResponse,
    EvidenceAnchorStatus,
    StoryEvidenceAuditResponse,
)
from newstrace.utils import ensure_utc, normalize_unicode, truncate

PASSAGE_PREVIEW = 1200
CONTEXT_PREVIEW = 120
STORED_EXCERPT_LIMIT = 400


def build_evidence_audit(
    story_id: int, claims: Sequence[tuple[Claim, list[ClaimEvidence]]]
) -> StoryEvidenceAuditResponse:
    """Inspect eagerly loaded evidence without SQL, writes, or re-extraction.

    Rule extraction offsets index the normalized body, not raw HTML or UTF-8
    bytes. Normalize each article once per call. A stored truncated prefix
    cannot establish whether the rest of a historical passage has changed.
    """
    texts: dict[int, str] = {}
    rows: list[EvidenceAnchorResponse] = []
    for claim, evidence in claims:
        for item in evidence:
            article = item.article
            row = EvidenceAnchorResponse(
                evidence_id=item.id,
                claim_id=claim.id,
                claim_text=claim.normalized_claim,
                article_id=item.article_id,
                stance=item.stance,
                stored_excerpt=item.excerpt,
                excerpt_start=item.excerpt_start,
                excerpt_end=item.excerpt_end,
                status="missing_article",
            )
            if article is not None:
                if article.id not in texts:
                    texts[article.id] = normalize_unicode(article.body_text)
                text = texts[article.id]
                row.source_domain = article.source_domain
                row.title = article.title
                row.url = article.url
                row.published_at = ensure_utc(article.published_at)
                row.is_near_duplicate = bool(article.is_near_duplicate)
                row.normalized_text_length = len(text)
                start, end = item.excerpt_start, item.excerpt_end
                if not text:
                    row.status = "empty_text"
                elif not 0 <= start < end <= len(text):
                    row.status = "invalid_offsets"
                else:
                    passage = text[start:end]
                    row.passage_length = len(passage)
                    row.current_passage = passage[:PASSAGE_PREVIEW]
                    row.current_passage_truncated = len(passage) > PASSAGE_PREVIEW
                    row.context_before = text[max(0, start - CONTEXT_PREVIEW) : start]
                    row.context_after = text[end : end + CONTEXT_PREVIEW]
                    row.status = _passage_status(item.excerpt, passage)
            rows.append(row)
    exact = sum(r.status == "exact_match" for r in rows)
    prefix = sum(r.status == "prefix_match" for r in rows)
    return StoryEvidenceAuditResponse(
        story_id=story_id,
        claim_count=len(claims),
        claims_without_evidence=sum(not evidence for _, evidence in claims),
        evidence_count=len(rows),
        exact_match_count=exact,
        prefix_match_count=prefix,
        issue_count=len(rows) - exact - prefix,
        evidence=rows,
    )


def _passage_status(excerpt: str, passage: str) -> EvidenceAnchorStatus:
    if not excerpt:
        return "empty_excerpt"
    if excerpt == passage:
        return "exact_match"
    if len(passage) > STORED_EXCERPT_LIMIT and excerpt == truncate(passage, STORED_EXCERPT_LIMIT):
        return "prefix_match"
    return "text_mismatch"
