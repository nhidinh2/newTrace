"""Lexical novelty is inspectable evidence, not a claim or source judgment."""

from datetime import timedelta, timezone

import pytest

from newstrace.models import Article, StoryCluster
from newstrace.stories import StoryArticles, build_timeline
from newstrace.utils import jaccard, token_set
from tests.conftest import BASE_TIME


def report(aid: int, text: str, *, dated: bool = True, duplicate: bool = False) -> Article:
    return Article(
        id=aid,
        url=f"https://source{aid}.example/report",
        canonical_url=f"https://source{aid}.example/report",
        title="",
        description=text,
        source_domain=f"source{aid}.example",
        published_at=BASE_TIME + timedelta(hours=aid) if dated else None,
        is_near_duplicate=duplicate,
    )


def timeline(*articles: Article, include_duplicates: bool = True):
    return build_timeline(
        StoryArticles(story=StoryCluster(id=1, display_title="Story"), articles=list(articles)),
        include_duplicates=include_duplicates,
    )


def test_same_report_cannot_supply_its_own_prior_reporting() -> None:
    entry = timeline(report(1, "Alpha beta gamma delta. Alpha beta gamma delta."))[0]
    assert len(entry.new_sentences) == 2
    assert not entry.repeated_sentences
    assert all(a.compared_sentence_count == 0 for a in entry.sentence_assessments)
    assert all(a.best_match is None for a in entry.sentence_assessments)


@pytest.mark.parametrize("text", ["Brief update.", "Go go go go go.", "!!!"])
def test_short_sentences_are_unclassified_without_fabricated_overlap(text: str) -> None:
    first, second = timeline(report(1, text), report(2, text))
    for entry in (first, second):
        assert not entry.new_sentences
        assert not entry.repeated_sentences
        assessment = entry.sentence_assessments[0]
        assert assessment.status == "insufficient_tokens"
        assert assessment.best_match is None
        assert assessment.compared_sentence_count == 0


def test_repeated_passages_remain_candidates_for_later_reports() -> None:
    entries = timeline(
        report(3, "Gamma delta epsilon zeta."),
        report(1, "Alpha beta gamma delta."),
        report(2, "Alpha beta gamma delta epsilon zeta."),
    )
    assessment = entries[2].sentence_assessments[0]
    assert assessment.status == "lexical_overlap"
    assert assessment.compared_sentence_count == 2
    match = assessment.best_match
    assert match.article_id == 2
    assert match.text == "Alpha beta gamma delta epsilon zeta."
    assert match.similarity == pytest.approx(4 / 6)
    assert match.temporal_relation == "earlier_publication"
    assert entries[2].repeated_sentences == [assessment.text]


def test_exact_threshold_is_overlap_and_best_below_threshold_is_still_inspectable() -> None:
    entries = timeline(
        report(1, "Alpha beta gamma delta."),
        report(2, "Alpha beta gamma epsilon."),
        report(3, "Alpha theta iota kappa."),
    )
    assert entries[1].sentence_assessments[0].status == "lexical_overlap"
    assert entries[1].sentence_assessments[0].best_match.similarity == 0.6
    a = entries[2].sentence_assessments[0]
    assert a.status == "potentially_new"
    assert a.best_match.article_id == 1  # first comparison-order match wins a tie
    assert a.best_match.similarity == pytest.approx(1 / 7)


def test_zero_overlap_distinguishes_comparison_from_no_prior_evidence() -> None:
    entries = timeline(report(1, "Alpha beta gamma delta."), report(2, "Theta iota kappa lambda."))
    assert entries[0].sentence_assessments[0].compared_sentence_count == 0
    a = entries[1].sentence_assessments[0]
    assert a.compared_sentence_count == 1
    assert a.best_match is None
    assert a.status == "potentially_new"


def test_duplicate_reports_never_supply_or_receive_sentence_classifications() -> None:
    articles = [
        report(1, "Alpha beta gamma delta.", duplicate=True),
        report(2, "Alpha beta gamma delta."),
        report(3, "Alpha beta gamma delta.", duplicate=True),
        report(4, "Alpha beta gamma delta."),
    ]
    entries = timeline(*articles)
    assert entries[0].sentence_assessments == entries[2].sentence_assessments == []
    assert entries[1].sentence_assessments[0].compared_sentence_count == 0
    assert entries[3].sentence_assessments[0].best_match.article_id == 2
    filtered = timeline(*articles, include_duplicates=False)
    assert [e.article.id for e in filtered] == [2, 4]
    assert [e.sentence_assessments for e in filtered] == [
        entries[1].sentence_assessments,
        entries[3].sentence_assessments,
    ]


def test_equal_timestamps_sort_by_id_without_claiming_earlier_publication() -> None:
    a, b = report(1, "Alpha beta gamma delta."), report(2, "Alpha beta gamma delta.")
    b.published_at = a.published_at.astimezone(timezone(timedelta(hours=5)))
    entries = timeline(b, a)
    assert [e.article.id for e in entries] == [1, 2]
    assert entries[1].sentence_assessments[0].best_match.temporal_relation == "equal_publication"
    assert b.published_at.utcoffset() == timedelta(hours=5)


@pytest.mark.parametrize("first_dated", [False, True])
def test_undated_comparisons_never_establish_chronology(first_dated: bool) -> None:
    entries = timeline(
        report(2, "Alpha beta gamma delta.", dated=False),
        report(1, "Alpha beta gamma delta.", dated=first_dated),
    )
    assert entries[1].sentence_assessments[0].best_match.temporal_relation == "unknown_publication"
    assert [e.is_first_report for e in entries] == [first_dated, False]


def test_full_sentences_determine_score_even_when_previews_are_identical() -> None:
    prefix = " ".join(f"token{i}" for i in range(80))
    first = prefix + " " + " ".join(f"old{i}" for i in range(80)) + "."
    second = prefix + " " + " ".join(f"new{i}" for i in range(80)) + "."
    a = timeline(report(1, first), report(2, second))[1].sentence_assessments[0]
    assert a.status == "potentially_new"
    assert a.text_truncated and a.best_match.text_truncated
    assert len(a.text) <= 320 and len(a.best_match.text) <= 320
    assert a.text == a.best_match.text
    assert a.best_match.similarity == jaccard(token_set(first), token_set(second))
    assert a.best_match.similarity == pytest.approx(1 / 3)


def test_empty_story_and_empty_text_have_no_sentence_assessments() -> None:
    assert timeline() == []
    article = report(1, "")
    assert timeline(article)[0].sentence_assessments == []
    # Article.body_text includes the title even with no description/excerpt.
    article.title = "Brief report"
    assert timeline(article)[0].sentence_assessments[0].status == "insufficient_tokens"


def test_match_sentence_index_counts_unclassified_sentences_too() -> None:
    entries = timeline(
        report(1, "Brief update. Alpha beta gamma delta. Alpha beta gamma delta."),
        report(2, "Alpha beta gamma delta."),
    )
    match = entries[1].sentence_assessments[0].best_match
    assert match.sentence_index == 1
    assert match.article_id == 1
    assert match.similarity == 1.0
    assert entries[1].sentence_assessments[0].compared_sentence_count == 2


def test_lexical_overlap_can_match_conflicting_numbers_without_claiming_agreement() -> None:
    entries = timeline(
        report(1, "Company announced revenue reached 42 million dollars."),
        report(2, "Company announced revenue reached 21 million dollars."),
    )
    assessment = entries[1].sentence_assessments[0]
    assert assessment.status == "lexical_overlap"
    assert "21" in assessment.text
    assert "42" in assessment.best_match.text
    assert assessment.best_match.similarity == pytest.approx(6 / 8)


def test_naive_sqlite_and_aware_timestamps_have_equal_publication_relation() -> None:
    a, b = report(1, "Alpha beta gamma delta."), report(2, "Alpha beta gamma delta.")
    a.published_at = BASE_TIME.replace(tzinfo=None)
    b.published_at = BASE_TIME
    entries = timeline(b, a)
    assert entries[1].sentence_assessments[0].best_match.temporal_relation == "equal_publication"
    assert a.published_at.tzinfo is None


def test_exact_candidate_pruning_matches_exhaustive_prior_sentence_scoring() -> None:
    import random

    from newstrace.clustering.labeling import split_sentences

    rng = random.Random(549)
    reports = []
    for aid in range(1, 41):
        sentences = [
            " ".join(f"Term{i}" for i in sorted(rng.sample(range(14), rng.randint(4, 7)))) + "."
            for _ in range(2)
        ]
        reports.append(report(aid, " ".join(sentences), dated=aid % 5 != 0, duplicate=aid % 7 == 0))
    rng.shuffle(reports)
    entries = timeline(*reports)
    exhaustive = []
    for entry in entries:
        if entry.is_near_duplicate:
            assert not entry.sentence_assessments
            continue
        pending = []
        for index, text in enumerate(split_sentences(entry.article.body_text)):
            tokens = token_set(text)
            scores = [len(tokens & old) / len(tokens | old) for _, _, old in exhaustive]
            a = entry.sentence_assessments[index]
            assert a.compared_sentence_count == len(exhaustive)
            maximum = max(scores, default=0.0)
            assert a.status == ("lexical_overlap" if maximum >= 0.6 else "potentially_new")
            if maximum:
                best_aid, best_index, _ = exhaustive[scores.index(maximum)]
                assert a.best_match.article_id == best_aid
                assert a.best_match.sentence_index == best_index
                assert a.best_match.similarity == maximum
            else:
                assert a.best_match is None
            pending.append((entry.article.id, index, tokens))
        exhaustive.extend(pending)


@pytest.mark.parametrize("shared", [False, True])
def test_exact_pruning_avoids_redundant_and_zero_overlap_scoring(monkeypatch, shared: bool) -> None:
    from newstrace import timeline_evidence

    calls = []
    original = timeline_evidence.jaccard

    def counted(a, b):
        calls.append((a, b))
        return original(a, b)

    monkeypatch.setattr(timeline_evidence, "jaccard", counted)
    articles = [
        report(aid, " ".join(f"Term{0 if shared else aid}word{i}" for i in range(4)) + ".")
        for aid in range(1, 61)
    ]
    entries = timeline(*articles)
    assert len(calls) == (59 if shared else 0)
    assert entries[-1].sentence_assessments[0].compared_sentence_count == 59
    if shared:
        assert entries[-1].sentence_assessments[0].best_match.article_id == 1
