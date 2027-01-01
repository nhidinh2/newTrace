"""Manual eligibility controls and an independent article-set coverage oracle."""

from __future__ import annotations

import random
from datetime import UTC, datetime

import pytest

from newstrace.claims.coverage import COVERAGE_NOTE, ClaimCoverage, build_claim_coverage
from newstrace.models import Article, Claim, ClaimEvidence, StoryCluster
from newstrace.stories import StoryArticles


def article(i, domain, duplicate=False):
    return Article(
        id=i,
        source_domain=domain,
        is_near_duplicate=duplicate,
        title=f"Report {i}",
        url=f"https://example.com/{i}",
        published_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def evidence(i, claim_id, source, stance="reports"):
    row = ClaimEvidence(
        id=i,
        claim_id=claim_id,
        article_id=source.id if source else 9999,
        excerpt=f"Stored passage {i}",
        stance=stance,
    )
    row.article = source
    return row


def bundle(sources):
    return StoryArticles(story=StoryCluster(id=1, display_title="Story"), articles=sources)


def test_sparse_cells_count_articles_not_passages_or_agreement():
    a, b, c, copy, unknown, outside = [
        article(1, " Alpha.Example "),
        article(2, "alpha.example"),
        article(3, "beta.example"),
        article(4, "wire.example", True),
        article(5, "  "),
        article(6, "outside.example"),
    ]
    claim = Claim(id=10, normalized_claim="Stored claim")
    entries = [
        evidence(i, 10, source, stance)
        for i, source, stance in [
            (1, a, "reports"),
            (2, a, "supports"),
            (3, b, "disputes"),
            (4, c, "unclear"),
            (5, copy, "supports"),
            (6, unknown, "reports"),
            (7, outside, "reports"),
            (8, None, "reports"),
        ]
    ]
    entries[0].excerpt = "Full stored excerpt " * 200
    result = build_claim_coverage(bundle([a, b, c, copy, unknown]), [(claim, entries)])
    assert [(s.domain, s.article_count) for s in result.sources] == [
        ("alpha.example", 2),
        ("beta.example", 1),
    ]
    row = result.claims[0]
    assert (row.domain_count, row.article_count) == (2, 3)
    assert [c.model_dump() for c in row.cells] == [
        {
            "domain": "alpha.example",
            "article_count": 2,
            "evidence_count": 3,
            "stances": ["disputes", "reports", "supports"],
        },
        {"domain": "beta.example", "article_count": 1, "evidence_count": 1, "stances": ["unclear"]},
    ]
    assert result.excluded_evidence_counts == {
        "near_duplicate": 1,
        "unknown_domain": 1,
        "outside_story": 1,
        "missing_article": 1,
    }
    assert result.evidence_count == len(row.evidence) == 8
    assert row.evidence[0].excerpt == entries[0].excerpt
    assert row.evidence[0].published_at.utcoffset().total_seconds() == 0
    assert result.duplicate_member_count == result.unknown_domain_member_count == 1
    assert "not that the publisher omitted" in result.note
    assert ClaimCoverage.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("seed", range(12))
def test_seeded_coverage_matches_article_set_oracle_and_order_permutations(seed):
    rng = random.Random(seed)
    sources = [
        article(
            i,
            rng.choice(["a.example", " A.EXAMPLE ", "b.example", "c.example", " "]),
            duplicate=rng.random() < 0.25,
        )
        for i in range(1, 26)
    ]
    members = sources[:20]
    loaded = []
    counter = 0
    for i in range(13):
        claim = Claim(id=i + 1, normalized_claim=f"Claim {i}")
        entries = []
        for _ in range(rng.randrange(20)):
            counter += 1
            entries.append(
                evidence(
                    counter,
                    claim.id,
                    rng.choice(sources),
                    rng.choice(["reports", "supports", "disputes", "unclear"]),
                )
            )
        loaded.append((claim, entries))
    result = build_claim_coverage(bundle(members), loaded)
    expected_domains = sorted(
        {
            a.source_domain.strip().lower()
            for a in members
            if not a.is_near_duplicate and a.source_domain.strip()
        }
    )
    assert [s.domain for s in result.sources] == expected_domains
    by_id = {claim.id: entries for claim, entries in loaded}
    for row in result.claims:
        expected = {}
        for domain in expected_domains:
            ids = {
                a.id
                for a in members
                if not a.is_near_duplicate
                and a.source_domain.strip().lower() == domain
                and any(e.article_id == a.id for e in by_id[row.claim_id])
            }
            if ids:
                expected[domain] = len(ids)
        assert {c.domain: c.article_count for c in row.cells} == expected
        assert row.article_count == sum(expected.values())
        assert row.domain_count == len(expected)
    assert result.evidence_count == sum(len(entries) for _, entries in loaded)
    assert result.evidence_count == sum(result.excluded_evidence_counts.values()) + sum(
        c.evidence_count for row in result.claims for c in row.cells
    )
    rng.shuffle(members)
    rng.shuffle(loaded)
    for _, entries in loaded:
        rng.shuffle(entries)
    assert build_claim_coverage(bundle(members), loaded).model_dump() == result.model_dump()


def test_empty_sources_claims_and_zero_evidence_are_retained():
    result = build_claim_coverage(bundle([]), [])
    assert result.claims == result.sources == []
    assert result.evidence_count == 0
    assert result.excluded_evidence_counts == {}
    result = build_claim_coverage(
        bundle([article(1, "no-evidence.example")]),
        [(Claim(id=3, normalized_claim="No evidence"), [])],
    )
    assert result.sources[0].domain == "no-evidence.example"
    assert result.claims[0].domain_count == result.claims[0].article_count == 0
    assert result.claims[0].cells == result.claims[0].evidence == []


def test_exclusion_precedence_and_current_member_metadata():
    old = article(1, "old.example")
    current = article(1, "new.example")
    outsider = article(2, " ", True)
    unknown_copy = article(3, " ", True)
    result = build_claim_coverage(
        bundle([current, unknown_copy]),
        [
            (
                Claim(id=1, normalized_claim="Claim"),
                [evidence(1, 1, old), evidence(2, 1, outsider), evidence(3, 1, unknown_copy)],
            )
        ],
    )
    assert [e.eligibility for e in result.claims[0].evidence] == [
        "included",
        "outside_story",
        "near_duplicate",
    ]
    assert result.claims[0].cells[0].domain == "new.example"
    assert result.unknown_domain_member_count == 0
    assert result.note == COVERAGE_NOTE
