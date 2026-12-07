"""Stored copy-link interpretation, with explicit broken and boundary cases."""

from __future__ import annotations

from itertools import permutations

import pytest

from newstrace.models import Article, StoryCluster
from newstrace.provenance import story_provenance, trace_copy_path
from newstrace.stories import StoryArticles
from tests.conftest import BASE_TIME


def report(article_id, parent=None, *, copy=False, domain=None):
    return Article(
        id=article_id,
        title=f"Report {article_id}",
        url=f"https://source.example/report/{article_id}",
        canonical_url=f"https://source.example/report/{article_id}",
        source_domain=domain if domain is not None else f"source{article_id}.example",
        published_at=BASE_TIME if article_id % 2 else None,
        is_near_duplicate=copy,
        duplicate_of_article_id=parent,
        duplicate_reason="exact_text" if copy else None,
        duplicate_similarity=1.0 if copy else None,
        normalized_text_hash=f"text-{article_id}",
        normalized_title_hash=f"title-{article_id}",
    )


def bundle(articles):
    return StoryArticles(
        story=StoryCluster(id=1, display_title="Copy provenance"), articles=articles
    )


def test_resolved_chains_keep_reports_domains_and_detection_evidence(session):
    articles = [report(1), report(2, 1, copy=True), report(3, 2, copy=True), report(4)]
    audit = story_provenance(session, bundle(articles))
    assert (audit.article_count, audit.marked_copy_count) == (4, 2)
    assert (audit.resolved_copy_count, audit.unresolved_copy_count) == (2, 0)
    assert [e.status for e in audit.entries] == [
        "not_marked_duplicate",
        "resolved",
        "resolved",
        "not_marked_duplicate",
    ]
    assert [e.reference_article_id for e in audit.entries] == [1, 1, 1, 4]
    assert [e.link_count for e in audit.entries] == [0, 1, 2, 0]
    assert [(f.reference_article_id, f.copy_count) for f in audit.families] == [(1, 2)]
    assert audit.articles[1].duplicate_reason == "exact_text"
    assert audit.articles[1].duplicate_similarity == 1.0
    assert audit.articles[1].published_at is None
    assert audit.articles[0].published_at == BASE_TIME
    assert trace_copy_path(audit, 3).article_ids == [3, 2, 1]
    assert trace_copy_path(audit, 3).stop == "reference"
    assert "not proof of authorship" in audit.note
    assert "not calibrated probabilities" in audit.note


@pytest.mark.parametrize(
    ("articles", "statuses", "path", "stop", "next_id"),
    [
        ([report(1, copy=True)], ["missing_parent"], [1], "missing_parent", None),
        ([report(1, 999, copy=True)], ["missing_parent"], [1], "missing_parent", 999),
        ([report(1, 1, copy=True)], ["cycle"], [1], "cycle", 1),
        (
            [report(1, 2, copy=True), report(2, 1, copy=True)],
            ["cycle", "cycle"],
            [1, 2],
            "cycle",
            1,
        ),
        (
            [report(1, 2, copy=True), report(2, 2, copy=True)],
            ["cycle", "cycle"],
            [1, 2],
            "cycle",
            2,
        ),
        (
            [report(1, 2, copy=True), report(2, copy=True)],
            ["missing_parent", "missing_parent"],
            [1, 2],
            "missing_parent",
            None,
        ),
        (
            [report(1, 2, copy=True), report(2, 999)],
            ["unflagged_link", "unflagged_link"],
            [1, 2],
            "unflagged_link",
            None,
        ),
        ([report(1, 999)], ["unflagged_link"], [1], "unflagged_link", None),
    ],
)
def test_unresolved_routes_never_become_resolved_families(
    session, articles, statuses, path, stop, next_id
):
    audit = story_provenance(session, bundle(articles))
    assert [entry.status for entry in audit.entries] == statuses
    assert all(
        entry.reference_article_id is None and entry.link_count is None for entry in audit.entries
    )
    assert audit.families == []
    assert audit.resolved_copy_count == 0
    assert audit.unresolved_copy_count == sum(a.is_near_duplicate for a in articles)
    result = trace_copy_path(audit, 1)
    assert (result.article_ids, result.stop, result.next_article_id) == (path, stop, next_id)


def test_input_order_does_not_change_cycles_branches_or_family_ties(session):
    articles = [
        report(1),
        report(2, 1, copy=True),
        report(3),
        report(4, 3, copy=True),
        report(5, 5, copy=True),
    ]
    expected = story_provenance(session, bundle(articles)).model_dump()
    for order in permutations(articles):
        assert story_provenance(session, bundle(list(order))).model_dump() == expected
    assert [family["reference_article_id"] for family in expected["families"]] == [1, 3]


def test_deep_chain_resolves_without_recursion_and_preview_is_bounded(session):
    # The first walk visits every node, exposing recursive and quadratic path storage designs.
    articles = [report(i, i + 1, copy=True) for i in range(1, 5001)] + [report(5001)]
    audit = story_provenance(session, bundle(articles))
    assert audit.entries[0].reference_article_id == 5001
    assert audit.entries[0].link_count == 5000
    assert audit.resolved_copy_count == 5000
    path = trace_copy_path(audit, 1)
    assert path.article_ids == list(range(1, 26))
    assert (path.stop, path.next_article_id) == ("limit", 26)
    assert trace_copy_path(audit, 5001, max_nodes=1).stop == "reference"


@pytest.mark.parametrize("limit", [0, -1])
def test_preview_rejects_invalid_limits(session, limit):
    with pytest.raises(ValueError, match="positive"):
        trace_copy_path(story_provenance(session, bundle([report(1)])), 1, max_nodes=limit)


def test_preview_rejects_reports_outside_the_story(session):
    with pytest.raises(ValueError, match="not in the audited story"):
        trace_copy_path(story_provenance(session, bundle([report(1)])), 2)


def test_empty_story_and_same_domain_copies(session):
    empty = story_provenance(session, bundle([]))
    assert empty.article_count == empty.marked_copy_count == empty.unresolved_copy_count == 0
    assert empty.entries == empty.articles == empty.families == []
    articles = [report(1, domain=""), report(2, 1, copy=True, domain="")]
    audit = story_provenance(session, bundle(articles))
    assert audit.resolved_copy_count == 1
    assert audit.articles[0].source_domain == ""
    assert audit.families[0].copy_count == 1  # Reports, never distinct-domain counts.
