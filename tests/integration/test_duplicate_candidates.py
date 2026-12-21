"""Duplicate decisions must use eligible reports and each signal's own threshold."""

from __future__ import annotations

import math
from datetime import timedelta

import pytest
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from newstrace.config import get_settings
from newstrace.ingestion import deduplicate
from newstrace.ingestion.base import RawArticle
from newstrace.ingestion.deduplicate import DuplicateDetector, index_article, title_similarity
from newstrace.ingestion.normalize import normalize_article
from newstrace.ingestion.pipeline import persist_articles
from newstrace.models import Article, ClusterMembership, StoryCluster
from newstrace.pipeline import index_articles
from tests.conftest import BASE_TIME

HEADLINE = "Researchers announce satellite mission to study ocean temperatures"
BODY = "The satellite will measure global sea temperatures from its new orbit."


def _raw(index: int, *, title: str = HEADLINE, excerpt: str = BODY) -> RawArticle:
    return RawArticle(
        url=f"https://publisher{index}.example/report",
        title=title,
        excerpt=excerpt,
        published_at=BASE_TIME,
    )


def _store(session: Session, raw: RawArticle, **overrides) -> Article:
    normalized = normalize_article(raw)
    article = Article(
        url=normalized.url,
        canonical_url=normalized.canonical_url,
        title=normalized.title,
        excerpt=normalized.excerpt,
        source_domain=normalized.source_domain,
        normalized_text_hash=normalized.normalized_text_hash,
        normalized_title_hash=normalized.normalized_title_hash,
        published_at=normalized.published_at,
    )
    for key, value in overrides.items():
        setattr(article, key, value)
    session.add(article)
    session.flush()
    index_article(session, article)
    session.flush()
    return article


@pytest.mark.parametrize("excluded", ["old", "future", "copy"])
def test_ineligible_reports_cannot_consume_candidate_budget(
    session: Session, excluded: str
) -> None:
    for i in range(3):
        _store(
            session,
            _raw(i, title=f"{HEADLINE} | The Herald"),
            published_at=BASE_TIME
            + timedelta(days={"old": -10, "future": 10, "copy": 0}[excluded]),
            is_near_duplicate=excluded == "copy",
        )
    original = _store(session, _raw(10, title=f"{HEADLINE} | Daily News"))
    probe = normalize_article(_raw(20))
    detector = DuplicateDetector(session, max_candidates=1)
    assert detector._candidate_ids(probe) == [original.id]
    verdict = detector.check(probe)
    assert verdict.is_duplicate
    assert verdict.duplicate_of_id == original.id
    assert verdict.reason == "title_similarity"
    assert detector.last_candidate_count == 1


def test_lowered_title_threshold_finds_pair_without_shared_keys(session: Session) -> None:
    left = "extraordinarysharedterminology0 alpha"
    right = "extraordinarysharedterminology0 beta"
    assert not deduplicate.title_blocking_tokens(left) & deduplicate.title_blocking_tokens(right)
    score = title_similarity(left, right)
    assert 0.5 < score < 0.9
    original = _store(session, _raw(1, title=left, excerpt=""))
    verdict = DuplicateDetector(session, title_threshold=0.5).check(
        normalize_article(_raw(2, title=right, excerpt=""))
    )
    assert verdict.is_duplicate
    assert verdict.duplicate_of_id == original.id
    assert verdict.reason == "title_similarity"
    assert verdict.similarity == score


def test_lowered_excerpt_threshold_finds_pair_without_shared_bands(
    session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One differing bit per band is the first distance with no shared band.
    changed = sum(1 << (8 * band) for band in range(8))
    monkeypatch.setattr(deduplicate, "simhash", lambda text: 0 if text == "left" else changed)
    assert not set(deduplicate.band_keys(0)) & set(deduplicate.band_keys(changed))
    original = _store(session, _raw(1, title="alpha", excerpt="left"))
    verdict = DuplicateDetector(session, excerpt_threshold=0.875).check(
        normalize_article(_raw(2, title="beta", excerpt="right"))
    )
    assert verdict.is_duplicate
    assert verdict.duplicate_of_id == original.id
    assert verdict.reason == "excerpt_simhash"
    assert verdict.similarity == 0.875


@pytest.mark.parametrize("title_threshold", [0.95, 1.0])
def test_title_must_pass_its_own_threshold(
    session: Session, monkeypatch: pytest.MonkeyPatch, title_threshold: float
) -> None:
    _store(session, _raw(1, title=f"{HEADLINE} | The Herald", excerpt=""))
    monkeypatch.setattr(deduplicate, "title_similarity", lambda *_: 0.93)
    verdict = DuplicateDetector(session, title_threshold=title_threshold).check(
        normalize_article(_raw(2, excerpt=""))
    )
    assert not verdict.is_duplicate


@pytest.mark.parametrize("options", [{"title_threshold": 0.5}, {"excerpt_threshold": 0.5}])
def test_fallback_still_filters_before_capping(session: Session, options: dict) -> None:
    _store(session, _raw(1), published_at=BASE_TIME - timedelta(days=10))
    _store(session, _raw(2), is_near_duplicate=True)
    undated = _store(session, _raw(3, title="unrelated original", excerpt=""), published_at=None)
    detector = DuplicateDetector(session, max_candidates=1, **options)
    assert detector._candidate_ids(normalize_article(_raw(4))) == [undated.id]


@pytest.mark.parametrize("offset", [-96, 96])
def test_window_boundaries_are_inclusive(session: Session, offset: int) -> None:
    original = _store(
        session,
        _raw(1, title=f"{HEADLINE} | The Herald"),
        published_at=BASE_TIME + timedelta(hours=offset),
    )
    assert DuplicateDetector(session)._candidate_ids(normalize_article(_raw(2))) == [original.id]


def test_undated_probe_keeps_dated_originals(session: Session) -> None:
    original = _store(
        session,
        _raw(1, title=f"{HEADLINE} | The Herald"),
        published_at=BASE_TIME - timedelta(days=99),
    )
    probe = _raw(2)
    probe.published_at = None
    assert DuplicateDetector(session)._candidate_ids(normalize_article(probe)) == [original.id]


def test_exact_checks_keep_precedence_outside_candidate_window(session: Session) -> None:
    original = _store(session, _raw(1), published_at=BASE_TIME - timedelta(days=99))
    detector = DuplicateDetector(session, max_candidates=1)
    assert detector.check(normalize_article(_raw(1))).reason == "canonical_url"
    exact_text = detector.check(normalize_article(_raw(2)))
    assert exact_text.reason == "normalized_text_hash"
    assert exact_text.duplicate_of_id == original.id
    assert (
        detector.check(normalize_article(_raw(3, excerpt="different body"))).reason == "title_hash"
    )


def test_ingestion_copy_link_and_story_source_count_survive_crowded_archive(
    session: Session,
) -> None:
    _store(
        session,
        _raw(1, title=f"{HEADLINE} | The Herald"),
        published_at=BASE_TIME - timedelta(days=99),
    )
    original = _store(session, _raw(2, title=f"{HEADLINE} | Daily News"))
    settings = get_settings().model_copy(update={"near_duplicate_max_candidates": 1})
    result = persist_articles(session, [_raw(3)], settings=settings)
    session.commit()
    assert result.inserted == 0
    assert result.duplicates == 1
    copy = session.get(Article, result.article_ids[0])
    assert copy is not None
    assert copy.duplicate_of_article_id == original.id
    assert copy.duplicate_reason == "title_similarity"
    index_articles(session, [original.id, copy.id], settings=settings, extract_claims=False)
    memberships = list(session.scalars(select(ClusterMembership)))
    assert len({member.story_cluster_id for member in memberships}) == 1
    story = session.get(StoryCluster, memberships[0].story_cluster_id)
    assert story is not None
    assert story.article_count == 2
    assert story.distinct_domain_count == 1
    repeated = persist_articles(session, [_raw(3)], settings=settings)
    assert repeated.skipped == 1
    assert repeated.article_ids == []


@pytest.mark.parametrize("field", ["title_threshold", "excerpt_threshold"])
@pytest.mark.parametrize("value", [-0.01, 1.01, math.inf, math.nan])
def test_invalid_thresholds_fail_before_database_reads(
    session: Session, field: str, value: float
) -> None:
    with pytest.raises(ValueError, match=field):
        DuplicateDetector(session, **{field: value})


@pytest.mark.parametrize(
    "options", [{"max_candidates": 0}, {"max_candidates": -1}, {"window_hours": -1}]
)
def test_invalid_budgets_are_rejected(session: Session, options: dict) -> None:
    with pytest.raises(ValueError):
        DuplicateDetector(session, **options)


@pytest.mark.parametrize("fallback", [False, True])
def test_query_and_hydration_budget_is_bounded_after_filtering(
    session: Session, fallback: bool
) -> None:
    for i in range(405):
        _store(session, _raw(i), is_near_duplicate=True)
    originals = [_store(session, _raw(500 + i)) for i in range(9)]
    expected = [article.id for article in originals[:7]]
    session.commit()
    session.expunge_all()
    engine = session.get_bind()
    reads = []
    loaded = []

    def capture(_conn, _cursor, statement, parameters, _context, _executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            reads.append((statement, parameters))

    def hydrate(_session, instance):
        loaded.append(instance)

    event.listen(engine, "before_cursor_execute", capture)
    event.listen(session, "loaded_as_persistent", hydrate)
    try:
        detector = DuplicateDetector(
            session, max_candidates=7, title_threshold=0.5 if fallback else 0.9
        )
        candidates = detector._candidates(normalize_article(_raw(999)))
    finally:
        event.remove(engine, "before_cursor_execute", capture)
        event.remove(session, "loaded_as_persistent", hydrate)
    assert [candidate.id for candidate in candidates] == expected
    assert detector.last_candidate_count == 7
    assert len(loaded) == 7
    assert len(reads) == 2
    assert "LIMIT" in reads[0][0]
    assert reads[0][1][-2:] == (8, 0)  # Seven IDs plus one unhydrated lookahead.
    assert len(reads[1][1]) == 7


@pytest.mark.parametrize("offset", [timedelta(microseconds=1), -timedelta(microseconds=1)])
def test_reports_just_outside_window_are_excluded(session: Session, offset: timedelta) -> None:
    edge = timedelta(hours=96) if offset > timedelta(0) else -timedelta(hours=96)
    _store(session, _raw(1), published_at=BASE_TIME + edge + offset)
    assert DuplicateDetector(session)._candidate_ids(normalize_article(_raw(2))) == []


@pytest.mark.parametrize(
    "title_score,excerpt_score,expected_reason",
    [
        (0.94, 0.875, "excerpt_simhash"),
        (0.95, 0.875, "title_similarity"),
        (0.94, 0.859375, None),
    ],
)
def test_signal_thresholds_and_priority_at_exact_boundaries(
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    title_score: float,
    excerpt_score: float,
    expected_reason: str | None,
) -> None:
    bits = round((1 - excerpt_score) * 64)
    monkeypatch.setattr(
        deduplicate, "simhash", lambda text: 0 if text == "left" else (1 << bits) - 1
    )
    original = _store(session, _raw(1, title="alpha", excerpt="left"))
    monkeypatch.setattr(deduplicate, "title_similarity", lambda *_: title_score)
    verdict = DuplicateDetector(session, title_threshold=0.95, excerpt_threshold=0.875).check(
        normalize_article(_raw(2, title="beta", excerpt="right"))
    )
    assert verdict.is_duplicate == (expected_reason is not None)
    assert verdict.reason == expected_reason
    if expected_reason:
        assert verdict.duplicate_of_id == original.id
        assert verdict.similarity == (
            title_score if expected_reason == "title_similarity" else excerpt_score
        )


def test_zero_threshold_can_find_an_unkeyed_original(session: Session) -> None:
    original = _store(session, _raw(1, title="", excerpt=""))
    verdict = DuplicateDetector(session, title_threshold=0).check(
        normalize_article(_raw(2, title="different", excerpt=""))
    )
    assert verdict.is_duplicate
    assert verdict.duplicate_of_id == original.id
    assert verdict.similarity == 0


def test_highest_score_wins_and_equal_scores_choose_smallest_id(session: Session) -> None:
    first = _store(session, _raw(1, title=f"{HEADLINE} | The Herald"))
    _store(session, _raw(2, title=f"{HEADLINE} | Daily News"))
    assert DuplicateDetector(session).check(normalize_article(_raw(3))).duplicate_of_id == first.id
    # A lower-ID, weaker candidate must never win over a later stronger match.
    first.title = f"{HEADLINE} reportedly"
    first.excerpt = ""
    index_article(session, first)
    session.flush()
    assert DuplicateDetector(session).check(normalize_article(_raw(3))).duplicate_of_id != first.id
