"""Sparse, inspectable claim-to-domain coverage from stored evidence only."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from newstrace.models import Claim, ClaimEvidence
from newstrace.stories import StoryArticles
from newstrace.utils import ensure_utc

Eligibility = Literal[
    "included", "missing_article", "outside_story", "near_duplicate", "unknown_domain"
]

COVERAGE_NOTE = (
    "Cells count distinct current, non-duplicate story articles with stored claim evidence, "
    "including disputed or unclear stances. A blank cell means no eligible recorded evidence, "
    "not that the publisher omitted, denied or agreed with a claim. Extraction and grouping "
    "are heuristic and may be incomplete (automatic persistence normally caps at 40 groups). "
    "Domains are trimmed and lowercased; they do not establish ownership independence, "
    "confirmation or truth. Copies, unknown domains, missing articles and articles outside "
    "current story membership are excluded from cells but retained for inspection. "
    "Exclusion precedence: missing article, outside story, near-duplicate, unknown domain. "
    "Stored excerpts and stances are not revalidated against current article text. "
    "Reads reflect current local records, not a historical or transaction-isolated snapshot."
)


class CoverageSource(BaseModel):
    domain: str
    article_count: int


class CoverageEvidence(BaseModel):
    evidence_id: int
    article_id: int
    domain: str | None
    title: str
    url: str
    published_at: datetime | None
    excerpt: str
    stance: str
    eligibility: Eligibility


class CoverageCell(BaseModel):
    domain: str
    article_count: int
    evidence_count: int
    stances: list[str]


class CoverageClaim(BaseModel):
    claim_id: int
    text: str
    domain_count: int
    article_count: int
    cells: list[CoverageCell]
    evidence: list[CoverageEvidence]


class ClaimCoverage(BaseModel):
    schema_version: Literal[1] = 1
    story_id: int
    display_title: str
    sources: list[CoverageSource]
    claims: list[CoverageClaim]
    member_article_count: int
    duplicate_member_count: int
    unknown_domain_member_count: int
    evidence_count: int
    excluded_evidence_counts: dict[str, int] = Field(default_factory=dict)
    note: str = COVERAGE_NOTE


def build_claim_coverage(
    bundle: StoryArticles, claims: Sequence[tuple[Claim, list[ClaimEvidence]]]
) -> ClaimCoverage:
    """Build sparse cells in O(articles + evidence), plus deterministic sorting.

    Current member records supply eligibility/domain metadata. Evidence keeps its
    own row ID and stored excerpt; repeated passages never inflate article counts.
    No database access, text matching or extraction is performed here.
    """
    members = {article.id: article for article in bundle.articles}
    sources: Counter[str] = Counter()
    unknown = 0
    for member in members.values():
        if member.is_near_duplicate:
            continue
        member_domain = member.source_domain.strip().lower()
        if member_domain:
            sources[member_domain] += 1
        else:
            unknown += 1

    rows: list[CoverageClaim] = []
    excluded: Counter[str] = Counter()
    total_evidence = 0
    for claim, evidence in claims:
        groups: dict[str, list[CoverageEvidence]] = defaultdict(list)
        records: list[CoverageEvidence] = []
        for item in sorted(evidence, key=lambda e: e.id):
            article = members.get(item.article_id)
            if article is None:
                article = item.article
            domain = (article.source_domain.strip().lower() or None) if article else None
            eligibility: Eligibility
            if article is None:
                eligibility = "missing_article"
            elif item.article_id not in members:
                eligibility = "outside_story"
            elif article.is_near_duplicate:
                eligibility = "near_duplicate"
            elif domain is None:
                eligibility = "unknown_domain"
            else:
                eligibility = "included"
            record = CoverageEvidence(
                evidence_id=item.id,
                article_id=item.article_id,
                domain=domain,
                title=article.title if article else "",
                url=article.url if article else "",
                published_at=ensure_utc(article.published_at) if article else None,
                excerpt=item.excerpt,
                stance=item.stance,
                eligibility=eligibility,
            )
            records.append(record)
            if eligibility == "included" and domain is not None:
                groups[domain].append(record)
            else:
                excluded[eligibility] += 1
        cells = [
            CoverageCell(
                domain=domain,
                article_count=len({e.article_id for e in entries}),
                evidence_count=len(entries),
                stances=sorted({e.stance for e in entries}),
            )
            for domain, entries in sorted(groups.items())
        ]
        rows.append(
            CoverageClaim(
                claim_id=claim.id,
                text=claim.normalized_claim,
                domain_count=len(cells),
                article_count=sum(cell.article_count for cell in cells),
                cells=cells,
                evidence=records,
            )
        )
        total_evidence += len(records)
    return ClaimCoverage(
        story_id=bundle.story.id,
        display_title=bundle.story.display_title,
        sources=[CoverageSource(domain=d, article_count=sources[d]) for d in sorted(sources)],
        claims=sorted(rows, key=lambda row: (row.domain_count, row.claim_id)),
        member_article_count=len(members),
        duplicate_member_count=sum(bool(a.is_near_duplicate) for a in members.values()),
        unknown_domain_member_count=unknown,
        evidence_count=total_evidence,
        excluded_evidence_counts=dict(sorted(excluded.items())),
    )
