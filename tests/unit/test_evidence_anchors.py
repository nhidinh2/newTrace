"""Evidence anchors use the extractor's normalized character coordinates."""

import pytest

from newstrace.claims.anchors import build_evidence_audit
from newstrace.claims.extract import extract_claims
from newstrace.models import Article, Claim, ClaimEvidence
from newstrace.utils import normalize_unicode, truncate


def audit(text, excerpt, start, end, *, missing=False):
    article = Article(id=7, title="", excerpt=text, source_domain="alpha.example")
    evidence = ClaimEvidence(
        id=11,
        article_id=7,
        excerpt=excerpt,
        excerpt_start=start,
        excerpt_end=end,
        stance="reports",
        confidence=0.7,
        article=None if missing else article,
    )
    claim = Claim(id=3, normalized_claim="Stored claim", extraction_method="rule_v1")
    return build_evidence_audit(1, [(claim, [evidence])])


@pytest.mark.parametrize(
    "text",
    [
        "Northwind said revenue reached 42 million dollars on Tuesday.",
        "\tNorthwind\u0000 said\n revenue reached \uff14\uff12 million dollars on Tuesday.",
        "Northwind said revenue reached 42 million dollars on Tuesday. " * 2,
    ],
)
def test_actual_extractor_offsets_match_normalized_body(text):
    article = Article(id=7, title="\uff21 report", excerpt=text, source_domain="alpha.example")
    claims = extract_claims(article.body_text)
    assert claims
    for extracted in claims:
        report = audit(article.body_text, extracted.text, extracted.start, extracted.end)
        item = report.evidence[0]
        assert item.status == "exact_match"
        assert item.current_passage == extracted.text
        assert item.normalized_text_length == len(normalize_unicode(article.body_text))
        assert report.exact_match_count == 1
        assert report.issue_count == 0


@pytest.mark.parametrize("start,end", [(-1, 4), (0, 99), (4, 2), (1, 1), (0, 0)])
def test_invalid_offsets_are_not_silently_sliced(start, end):
    item = audit("Some text.", "Some", start, end).evidence[0]
    assert item.status == "invalid_offsets"
    assert item.current_passage is None


def test_changed_text_is_visible_without_reanchoring():
    report = audit("Before. Changed figure. After.", "Original text.", 8, 23)
    item = report.evidence[0]
    assert item.status == "text_mismatch"
    assert item.stored_excerpt == "Original text."
    assert item.current_passage == "Changed figure."
    assert item.context_before == "Before. "
    assert item.context_after == " After."
    assert report.issue_count == 1


def test_matching_text_elsewhere_does_not_relocate_the_recorded_anchor():
    report = audit("Changed words. Original text.", "Original text.", 0, 14)
    assert report.evidence[0].status == "text_mismatch"
    assert report.evidence[0].current_passage == "Changed words."


def test_truncated_storage_is_only_a_prefix_match():
    passage = "Northwind said " + "revenue " * 70 + "rose."
    excerpt = truncate(passage, 400)
    report = audit(passage, excerpt, 0, len(passage))
    assert report.evidence[0].status == "prefix_match"
    assert report.prefix_match_count == 1
    assert report.exact_match_count == 0
    # The historical excerpt cannot verify edits after its retained prefix.
    changed = passage[:-5] + "fell."
    assert len(changed) == len(passage)
    assert audit(changed, excerpt, 0, len(changed)).evidence[0].status == "prefix_match"
    assert audit("X" + passage[1:], excerpt, 0, len(passage)).evidence[0].status == "text_mismatch"


@pytest.mark.parametrize(
    "text,excerpt,missing,status",
    [
        ("", "stored", False, "empty_text"),
        ("Text.", "", False, "empty_excerpt"),
        ("Text.", "stored", True, "missing_article"),
    ],
)
def test_unavailable_evidence_has_explicit_status(text, excerpt, missing, status):
    report = audit(text, excerpt, 0, len(text), missing=missing)
    assert report.evidence[0].status == status
    assert report.issue_count == 1
    assert report.evidence[0].article_id == 7


def test_previews_and_context_are_bounded_but_full_passage_is_compared():
    passage = "word " * 500 + "end"
    text = "a" * 300 + passage + "b" * 300
    item = audit(text, passage, 300, 300 + len(passage)).evidence[0]
    assert item.status == "exact_match"
    assert len(item.current_passage) == 1200
    assert item.current_passage_truncated
    assert item.passage_length == len(passage)
    assert item.context_before == "a" * 120
    assert item.context_after == "b" * 120
    changed = passage[:-1] + "X"
    assert audit(text, changed, 300, 300 + len(passage)).evidence[0].status == "text_mismatch"


def test_empty_story_and_evidence_free_claims_remain_measured():
    report = build_evidence_audit(19, [(Claim(id=1, normalized_claim="No evidence"), [])])
    assert report.story_id == 19
    assert report.claim_count == report.claims_without_evidence == 1
    assert report.evidence_count == report.issue_count == 0
    assert not report.evidence
    assert build_evidence_audit(19, []).claims_without_evidence == 0
