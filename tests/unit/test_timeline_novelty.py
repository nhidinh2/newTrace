"""Novelty equivalence, boundary cases and structural comparison budgets."""

from __future__ import annotations

import itertools
import math
import random
from datetime import timedelta

import pytest

from newstrace import novelty, stories
from newstrace.models import Article, StoryCluster
from newstrace.novelty import SentenceNoveltyIndex
from newstrace.stories import StoryArticles, build_timeline, sentence_is_new
from newstrace.utils import token_set
from tests.conftest import BASE_TIME


class LinearOracle:
    """The pre-index greedy rule, retaining only accepted token sets."""

    def __init__(self, *, threshold: float) -> None:
        self.threshold = threshold
        self.seen: list[set[str]] = []

    def accept(self, sentence: str) -> bool:
        accepted = sentence_is_new(sentence, self.seen, threshold=self.threshold)
        if accepted:
            self.seen.append(token_set(sentence))
        return accepted


@pytest.mark.parametrize("threshold", [0.01, 0.6, math.nextafter(0.6, 1), 0.9, 1.0])
def test_every_pair_of_small_token_sets_matches_linear_rule(threshold: float) -> None:
    vocabulary = [f"word{i}" for i in range(7)]
    sentences = [
        " ".join(subset)
        for length in range(3, 8)
        for subset in itertools.combinations(vocabulary, length)
    ]
    for first, second in itertools.product(sentences, repeat=2):
        index = SentenceNoveltyIndex(threshold=threshold)
        oracle = LinearOracle(threshold=threshold)
        assert index.accept(first) == oracle.accept(first)
        assert index.accept(second) == oracle.accept(second), (first, second, threshold)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("threshold", [0.2, 0.6, 1.0])
def test_changing_token_frequencies_and_greedy_history_match_oracle(
    seed: int, threshold: float
) -> None:
    rng = random.Random(seed)
    vocabulary = [f"token{i}" for i in range(60)]
    stream = [" ".join(rng.sample(vocabulary, rng.randrange(1, 35))) for _ in range(160)]
    stream += stream[:30][::-1]
    rng.shuffle(stream)
    index = SentenceNoveltyIndex(threshold=threshold)
    oracle = LinearOracle(threshold=threshold)
    assert [index.accept(s) for s in stream] == [oracle.accept(s) for s in stream]


def test_equal_unprobed_fraction_cannot_end_candidate_search() -> None:
    index = SentenceNoveltyIndex(threshold=0.6)
    assert index.accept("a b c d e f")
    # The four absent tokens are probed first. Stopping with 6/10 unprobed
    # would miss the repeated sentence at the inclusive threshold.
    assert not index.accept("a b c d e f g h i j")


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [(math.nextafter(0.6, 0), False), (0.6, False), (math.nextafter(0.6, 1), True)],
)
def test_jaccard_threshold_boundary(threshold: float, expected: bool) -> None:
    index = SentenceNoveltyIndex(threshold=threshold)
    assert index.accept("a b c d")
    assert index.accept("a b c e") is expected


def test_rejected_sentences_never_suppress_later_novelty() -> None:
    index = SentenceNoveltyIndex(threshold=0.6)
    assert not index.accept("a b c")
    assert index.accept("a b c d")
    assert not index.accept("a b c e")
    assert index.accept("a b e f")  # Similar only to the rejected sentence.
    assert not index.accept("A B E F!")


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1, math.nan, math.inf, -math.inf])
def test_invalid_thresholds_fail_clearly(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        SentenceNoveltyIndex(threshold=threshold)


def test_rare_tokens_skip_comparisons_even_with_common_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparisons = 0
    tokenizations = 0
    actual_jaccard = novelty.jaccard
    actual_token_set = novelty.token_set

    def compare(a: set[str], b: set[str]) -> float:
        nonlocal comparisons
        comparisons += 1
        return actual_jaccard(a, b)

    def tokenize(sentence: str) -> set[str]:
        nonlocal tokenizations
        tokenizations += 1
        return actual_token_set(sentence)

    monkeypatch.setattr(novelty, "jaccard", compare)
    monkeypatch.setattr(novelty, "token_set", tokenize)
    index = SentenceNoveltyIndex(threshold=0.6)
    for i in range(1000):
        assert index.accept(f"The company unique{i}a unique{i}b unique{i}c unique{i}d")
    assert comparisons == 0  # The linear rule needs 499,500 comparisons.
    assert tokenizations == 1000
    assert not index.accept("The company unique999a unique999b unique999c unique999d")
    assert comparisons == 1


def test_length_bound_skips_impossible_matches(monkeypatch: pytest.MonkeyPatch) -> None:
    index = SentenceNoveltyIndex(threshold=0.6)
    assert index.accept("a b c d")

    def fail_compare(a: set[str], b: set[str]) -> float:
        pytest.fail("a 4-token set cannot reach 0.6 against 10 tokens")

    monkeypatch.setattr(novelty, "jaccard", fail_compare)
    assert index.accept("a b c d e f g h i j")


def make_bundle() -> StoryArticles:
    long_sentence = " ".join(f"Word{i}" for i in range(90)) + "."
    texts = [
        "A b c d. A b c e. A b e f. OK.",
        "Copy exclusive brandnew material appears here.",
        "A b e f. The company published its results today.",
        "The company published its results today. Unexpected outcomes require further study.",
        long_sentence,
        long_sentence + " Undated material remains available for inspection.",
    ]
    articles = [
        Article(
            id=i + 1,
            title="",
            description=text,
            published_at=BASE_TIME + timedelta(hours=i // 2) if i < 5 else None,
            is_near_duplicate=i == 1,
            duplicate_of_article_id=1 if i == 1 else None,
        )
        for i, text in enumerate(texts)
    ]
    return StoryArticles(
        story=StoryCluster(id=1, display_title="Novelty regression"),
        articles=list(reversed(articles)),
        similarity_by_article={a.id: a.id / 10 for a in articles},
    )


@pytest.mark.parametrize("include_duplicates", [False, True])
def test_complete_timeline_matches_legacy_labels_and_metadata(
    monkeypatch: pytest.MonkeyPatch, include_duplicates: bool
) -> None:
    bundle = make_bundle()
    actual = build_timeline(bundle, include_duplicates=include_duplicates)
    monkeypatch.setattr(stories, "SentenceNoveltyIndex", LinearOracle)
    expected = build_timeline(bundle, include_duplicates=include_duplicates)
    assert actual == expected
    assert [entry.article.id for entry in actual] == (
        [1, 2, 3, 4, 5, 6] if include_duplicates else [1, 3, 4, 5, 6]
    )
    assert actual[0].is_first_report
    assert actual[-1].published_at is None
    long_output = next(e for e in actual if e.article.id == 5).new_sentences[0]
    assert len(long_output) <= 320 and long_output.endswith("…")


def test_empty_duplicate_only_and_separate_calls_do_not_share_state() -> None:
    bundle = StoryArticles(story=StoryCluster(id=1), articles=[])
    assert build_timeline(bundle) == []
    article = Article(id=1, title="Only copied material appears here", is_near_duplicate=True)
    bundle.articles = [article]
    assert build_timeline(bundle, include_duplicates=False) == []
    entry = build_timeline(bundle)[0]
    assert not entry.new_sentences and not entry.repeated_sentences and not entry.is_first_report
    article.is_near_duplicate = False
    assert build_timeline(bundle)[0].new_sentences == ["Only copied material appears here."]
    assert build_timeline(bundle)[0].new_sentences == ["Only copied material appears here."]
