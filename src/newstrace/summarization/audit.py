"""Inspect summary citation resolution and literal token coverage, without inference."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from newstrace.summarization.base import Evidence, StorySummary
from newstrace.utils import token_set, utcnow

SUPPORT_THRESHOLD = 0.6
AUDIT_NOTE = (
    "Resolution checks IDs within this summary, not the source article or historical text. "
    "Lexical overlap is the fraction of unique statement tokens found in one cited passage "
    "(excerpt, or title when the excerpt is blank). It does not verify truth, entailment, "
    "agreement, contradiction or source independence. Repeated IDs within a statement count once; "
    "IDs shared by multiple evidence records are ambiguous."
)


class CitationAssessment(BaseModel):
    evidence_id: str
    status: Literal[
        "missing_evidence", "ambiguous_evidence", "empty_text", "low_overlap", "lexical_overlap"
    ]
    token_coverage: float | None = None
    matched_tokens: int = 0
    passage_tokens: int = 0
    passage_field: Literal["excerpt", "title"] | None = None
    evidence: Evidence | None = None


class StatementCitationAudit(BaseModel):
    statement_index: int
    text: str
    statement_tokens: int
    fully_resolved: bool
    repeated_reference_count: int
    citations: list[CitationAssessment] = Field(default_factory=list)


class SummaryCitationAudit(BaseModel):
    schema_version: Literal[1] = 1
    story_id: int
    generated_at: datetime = Field(default_factory=utcnow)
    summary_method: str
    summary_generated_at: datetime | None = None
    overlap_threshold: float = SUPPORT_THRESHOLD
    note: str = AUDIT_NOTE
    statement_count: int
    fully_resolved_statements: int
    uncited_statements: int
    reference_count: int
    resolved_reference_count: int
    lexical_overlap_count: int
    missing_reference_count: int
    ambiguous_reference_count: int
    repeated_reference_count: int
    evidence_records: list[Evidence] = Field(default_factory=list)
    statements: list[StatementCitationAudit] = Field(default_factory=list)


def audit_summary_citations(summary: StorySummary) -> SummaryCitationAudit:
    """Assess every distinct statement-to-evidence edge in the supplied summary.

    Uses the complete supplied strings. No database reads, text repair, reanchoring,
    generation, or changes to the summary. Statement indices are local to this output.
    """
    index = summary.evidence_index()
    evidence_counts = Counter(e.evidence_id for e in summary.evidence)
    passage_sets = {
        eid: token_set(e.excerpt if e.excerpt.strip() else e.title) for eid, e in index.items()
    }
    statements = []
    statuses: Counter[str] = Counter()
    for position, statement in enumerate(summary.statements):
        tokens = token_set(statement.text)
        citations = []
        ids = list(dict.fromkeys(statement.evidence_ids))
        for eid in ids:
            evidence = index.get(eid)
            if evidence is None:
                assessment = CitationAssessment(
                    evidence_id=eid,
                    status="ambiguous_evidence" if evidence_counts[eid] else "missing_evidence",
                )
            else:
                passage_tokens = passage_sets[eid]
                matched = len(tokens & passage_tokens)
                coverage = matched / len(tokens) if tokens else None
                assessment = CitationAssessment(
                    evidence_id=eid,
                    status=(
                        "empty_text"
                        if not tokens or not passage_tokens
                        else "lexical_overlap"
                        if coverage is not None and coverage >= SUPPORT_THRESHOLD
                        else "low_overlap"
                    ),
                    token_coverage=coverage,
                    matched_tokens=matched,
                    passage_tokens=len(passage_tokens),
                    passage_field="excerpt" if evidence.excerpt.strip() else "title",
                    evidence=evidence,
                )
            statuses[assessment.status] += 1
            citations.append(assessment)
        statements.append(
            StatementCitationAudit(
                statement_index=position,
                text=statement.text,
                statement_tokens=len(tokens),
                fully_resolved=bool(ids) and all(eid in index for eid in ids),
                repeated_reference_count=len(statement.evidence_ids) - len(ids),
                citations=citations,
            )
        )
    references = sum(statuses.values())
    missing = statuses["missing_evidence"]
    ambiguous = statuses["ambiguous_evidence"]
    return SummaryCitationAudit(
        story_id=summary.story_id,
        summary_method=summary.method,
        summary_generated_at=summary.generated_at,
        statement_count=len(statements),
        fully_resolved_statements=sum(s.fully_resolved for s in statements),
        uncited_statements=sum(not s.citations for s in statements),
        reference_count=references,
        resolved_reference_count=references - missing - ambiguous,
        lexical_overlap_count=statuses["lexical_overlap"],
        missing_reference_count=missing,
        ambiguous_reference_count=ambiguous,
        repeated_reference_count=sum(s.repeated_reference_count for s in statements),
        evidence_records=summary.evidence,
        statements=statements,
    )
