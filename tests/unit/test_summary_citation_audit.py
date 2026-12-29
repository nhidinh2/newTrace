"""Citation resolution and per-edge lexical diagnostics, including damaged summaries."""

from __future__ import annotations

import pytest

from newstrace.evaluation.summaries import evaluate_summary, statement_supported
from newstrace.summarization.audit import audit_summary_citations
from newstrace.summarization.base import Evidence, StorySummary, SummarySection, SummaryStatement
from newstrace.summarization.extractive import drop_uncited

TEXT = "Northwind said revenue reached forty million dollars"


def evidence(eid: str = "match", **kwargs) -> Evidence:
    return Evidence(
        **{
            "evidence_id": eid,
            "article_id": 1,
            "title": TEXT,
            "excerpt": TEXT,
            "source_domain": "alpha.example",
            "url": "https://alpha.example/report",
            **kwargs,
        }
    )


def statement(ids: list[str], text: str = TEXT) -> SummaryStatement:
    # Omitted evidence_ids currently gets the model's empty default. Audit this
    # real historical/input state without requiring model_construct.
    kwargs = {"evidence_ids": ids} if ids else {}
    return SummaryStatement(section=SummarySection.NEW_DEVELOPMENTS, text=text, **kwargs)


def summary(ids: list[str], records: list[Evidence], text: str = TEXT) -> StorySummary:
    return StorySummary(
        story_id=7, title="Revenue", statements=[statement(ids, text)], evidence=records
    )


def test_missing_reference_cannot_claim_complete_coverage() -> None:
    item = summary(["match", "missing"], [evidence()])
    before = item.model_dump_json()
    audit = audit_summary_citations(item)
    assert item.citation_coverage() == evaluate_summary(item).citation_coverage == 0
    assert item.validate_citations() == [TEXT]
    assert audit.fully_resolved_statements == 0
    assert audit.reference_count == 2
    assert audit.resolved_reference_count == audit.lexical_overlap_count == 1
    assert audit.missing_reference_count == 1
    assert audit.statements[0].citations[1].status == "missing_evidence"
    assert audit.statements[0].citations[1].evidence is None
    assert evaluate_summary(item).citation_resolution_rate == 0.5
    assert item.model_dump_json() == before


def test_good_citation_cannot_hide_an_irrelevant_citation() -> None:
    item = summary(
        ["match", "unrelated"], [evidence(), evidence("unrelated", excerpt="Train late")]
    )
    metrics = evaluate_summary(item)
    assert metrics.citation_coverage == metrics.citation_precision == 1
    assert metrics.citation_resolution_rate == 1
    assert metrics.citation_lexical_precision == 0.5
    audit = audit_summary_citations(item)
    assert [c.status for c in audit.statements[0].citations] == ["lexical_overlap", "low_overlap"]
    assert [c.token_coverage for c in audit.statements[0].citations] == [1, 0]


@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_evidence_does_not_depend_on_last_record(reverse: bool) -> None:
    records = [evidence(), evidence(excerpt="Train late", article_id=2)]
    item = summary(["match"], records[::-1] if reverse else records)
    assert item.evidence_index() == {}
    assert item.citation_coverage() == 0
    audit = audit_summary_citations(item)
    assert audit.ambiguous_reference_count == 1
    assert audit.resolved_reference_count == audit.lexical_overlap_count == 0
    assert audit.statements[0].citations[0].status == "ambiguous_evidence"
    assert audit.statements[0].citations[0].evidence is None
    assert audit.evidence_records == item.evidence
    assert len(audit.evidence_records) == 2
    assert {e.excerpt for e in audit.evidence_records} == {TEXT, "Train late"}
    assert drop_uncited(item).statements == []


def test_repeated_references_count_once_per_statement_but_not_across_statements() -> None:
    item = summary(["match", "match", "missing", "missing"], [evidence()])
    item.statements.append(statement(["match"]))
    audit = audit_summary_citations(item)
    assert audit.reference_count == 3
    assert audit.resolved_reference_count == audit.lexical_overlap_count == 2
    assert audit.repeated_reference_count == 2
    assert audit.fully_resolved_statements == 1
    assert item.citation_coverage() == evaluate_summary(item).citation_coverage == 0.5


@pytest.mark.parametrize("text,excerpt", [("", TEXT), ("!!!", TEXT), (TEXT, "!!!")])
def test_empty_tokens_resolve_without_claiming_overlap(text: str, excerpt: str) -> None:
    audit = audit_summary_citations(summary(["match"], [evidence(excerpt=excerpt)], text=text))
    assert audit.resolved_reference_count == 1
    assert audit.lexical_overlap_count == 0
    assert audit.statements[0].citations[0].status == "empty_text"


@pytest.mark.parametrize("excerpt", ["", " \n\t "])
def test_blank_excerpt_uses_title_and_discloses_fallback(excerpt: str) -> None:
    audit = audit_summary_citations(summary(["match"], [evidence(excerpt=excerpt)]))
    citation = audit.statements[0].citations[0]
    assert citation.passage_field == "title"
    assert citation.token_coverage == 1


def test_nonblank_excerpt_does_not_borrow_matching_title() -> None:
    audit = audit_summary_citations(
        summary(["match"], [evidence(excerpt="Unrelated train report")])
    )
    assert audit.statements[0].citations[0].passage_field == "excerpt"
    assert audit.lexical_overlap_count == 0


@pytest.mark.parametrize("matched,expected", [(2, "low_overlap"), (3, "lexical_overlap")])
def test_threshold_uses_unique_statement_tokens_and_is_inclusive(
    matched: int, expected: str
) -> None:
    text = "revenue profit sales income money money money"
    excerpt = " ".join(text.split()[:matched])
    audit = audit_summary_citations(summary(["match"], [evidence(excerpt=excerpt)], text=text))
    row = audit.statements[0]
    citation = row.citations[0]
    assert row.statement_tokens == 5
    assert citation.matched_tokens == matched
    assert citation.token_coverage == matched / 5
    assert citation.status == expected
    assert statement_supported(text, [excerpt]) == (expected == "lexical_overlap")


def test_no_citations_and_empty_summary_have_explicit_zero_populations() -> None:
    item = summary([], [evidence()])
    audit = audit_summary_citations(item)
    assert audit.uncited_statements == 1
    assert audit.reference_count == audit.fully_resolved_statements == 0
    assert item.validate_citations() == [TEXT]
    assert item.citation_coverage() == evaluate_summary(item).citation_coverage == 0
    item.statements = []
    audit = audit_summary_citations(item)
    assert audit.statement_count == audit.reference_count == 0
    assert audit.statements == []
    assert evaluate_summary(item).citation_lexical_precision == 0


def test_overlap_cannot_verify_negation_or_truth() -> None:
    item = summary(
        ["match"],
        [evidence(excerpt="Northwind said revenue has not reached forty million dollars")],
    )
    audit = audit_summary_citations(item)
    assert audit.lexical_overlap_count == 1
    assert "does not verify truth" in audit.note
    assert "contradiction" in audit.note


def test_full_passage_used_and_near_duplicates_remain_inspectable() -> None:
    item = summary(["match"], [evidence(excerpt="Unrelated " * 500 + TEXT, is_near_duplicate=True)])
    audit = audit_summary_citations(item)
    assert audit.lexical_overlap_count == 1
    citation = audit.statements[0].citations[0]
    assert citation.evidence is not None
    assert citation.evidence.excerpt.endswith(TEXT)
    assert citation.evidence.is_near_duplicate
    assert evaluate_summary(item).source_domain_diversity == 0


def test_domain_diversity_excludes_blank_and_normalizes_known_domains() -> None:
    item = summary(
        ["a", "b", "c"],
        [
            evidence("a", source_domain=" Alpha.Example "),
            evidence("b", source_domain="alpha.example"),
            evidence("c", source_domain="  "),
        ],
    )
    assert evaluate_summary(item).source_domain_diversity == 1


def test_all_statements_are_audited_and_serialization_preserves_opaque_ids() -> None:
    eid = "a/ñ<opaque>"
    item = summary([eid], [evidence(eid)])
    item.statements *= 45
    audit = audit_summary_citations(item)
    assert audit.statement_count == audit.reference_count == 45
    assert [s.statement_index for s in audit.statements] == list(range(45))
    assert audit.statements[-1].citations[0].evidence_id == eid
    assert audit.summary_method == item.method
    assert audit.summary_generated_at is None
    assert audit.generated_at.utcoffset().total_seconds() == 0
    assert type(audit).model_validate_json(audit.model_dump_json()) == audit
