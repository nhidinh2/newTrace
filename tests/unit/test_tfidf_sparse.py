"""Sparse lexical retrieval against an independent full-corpus scoring oracle."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from newstrace.retrieval.exact import TfidfRetriever


def _oracle(ids, texts, query, k, allowed=None):
    vectorizer = TfidfVectorizer(
        lowercase=True, sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=1
    )
    matrix = vectorizer.fit_transform(texts)
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel().astype(np.float32)
    order = np.lexsort((np.arange(len(ids)), -scores))
    return [
        (ids[row], float(scores[row]))
        for row in order
        if scores[row] > 0 and (allowed is None or ids[row] in allowed)
    ][: max(k, 0)]


@pytest.mark.parametrize("seed", range(12))
def test_sparse_search_matches_full_corpus_oracle(seed: int) -> None:
    rng = np.random.default_rng(seed)
    vocabulary = np.array(["solar", "grid", "energy", "quantum", "model", "trial", "report"])
    texts = [" ".join(rng.choice(vocabulary, size=int(rng.integers(1, 15)))) for _ in range(47)]
    texts += [texts[0]] * 8 + ["the and", "", "!!!"]
    ids = list(rng.permutation(np.arange(100, 100 + len(texts))).astype(int))
    retriever = TfidfRetriever(ids, texts)
    for query in ["solar grid energy", "quantum quantum model", "report trial", "zzzz", "the"]:
        for allowed in [None, set(), set(ids[::3]), {999999}, set(ids)]:
            for k in [-1, 0, 1, 5, len(ids) + 5]:
                expected = _oracle(ids, texts, query, k, allowed)
                hits = retriever.search(query, k=k, allowed_ids=allowed)
                assert [h.article_id for h in hits] == [row[0] for row in expected]
                np.testing.assert_allclose(
                    [h.score for h in hits], [row[1] for row in expected], rtol=1e-7
                )
                assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
                assert all(h.method == "tfidf" and h.signals == {"tfidf": h.score} for h in hits)


def test_rare_query_never_materializes_dense_corpus_scores(monkeypatch) -> None:
    ids = list(range(6000, 0, -1))
    texts = ["ordinary unrelated coverage"] * len(ids)
    texts[13] = "rareterm research finding"
    texts[5001] = texts[13]
    retriever = TfidfRetriever(ids, texts)

    def forbidden(*args, **kwargs):
        pytest.fail("query scoring must not materialize a dense corpus-sized score array")

    for cls in (csr_matrix, csc_matrix):
        monkeypatch.setattr(cls, "todense", forbidden)
        monkeypatch.setattr(cls, "toarray", forbidden)
    hits = retriever.search("rareterm", k=10)
    assert [h.article_id for h in hits] == [ids[13], ids[5001]]
    assert retriever.search("rareterm", allowed_ids={ids[5001]})[0].article_id == ids[5001]
    assert retriever.search("unknownterm") == []


@pytest.mark.parametrize(
    "k,allowed,query", [(0, None, "solar"), (-1, None, "solar"), (5, set(), "solar")]
)
def test_empty_searches_do_not_transform_queries(monkeypatch, k, allowed, query) -> None:
    retriever = TfidfRetriever([1], ["solar energy"])

    def forbidden(*args, **kwargs):
        pytest.fail("empty result requested; query transformation is unnecessary")

    monkeypatch.setattr(retriever.vectorizer, "transform", forbidden)
    assert retriever.search(query, k=k, allowed_ids=allowed) == []


@pytest.mark.parametrize("ids,texts", [([1], []), ([], ["solar"]), ([1, 2], ["solar"])])
def test_corpus_alignment_is_checked_before_fitting(ids, texts) -> None:
    with pytest.raises(ValueError, match="article_ids and texts"):
        TfidfRetriever(ids, texts)


def test_quantized_score_ties_still_use_corpus_order(monkeypatch) -> None:
    retriever = TfidfRetriever([9, 7, 3], ["solar"] * 3)
    # Different float64 weights collapse into one float32 retrieval-score tie.
    retriever.matrix = csc_matrix(np.array([[0.5], [0.500000001], [0.500000002]]))
    monkeypatch.setattr(retriever.vectorizer, "transform", lambda _: csr_matrix([[1.0]]))
    hits = retriever.search("solar", k=2)
    assert [h.article_id for h in hits] == [9, 7]
    assert [h.score for h in hits] == [0.5, 0.5]


def test_filtering_happens_before_top_k() -> None:
    retriever = TfidfRetriever([1, 2, 3], ["solar", "solar grid energy", "solar quantum trial"])
    assert [h.article_id for h in retriever.search("solar", k=1)] == [1]
    hits = retriever.search("solar", k=1, allowed_ids={2, 3})
    assert [h.article_id for h in hits] == [2]
    assert hits[0].rank == 1


def test_only_one_sparse_matrix_is_retained_and_counted() -> None:
    retriever = TfidfRetriever([1, 2], ["solar energy", "grid trial"])
    assert isinstance(retriever.matrix, csc_matrix)
    transposed = retriever.matrix.T
    for name in ("data", "indices", "indptr"):
        assert np.shares_memory(getattr(retriever.matrix, name), getattr(transposed, name))
    assert retriever.memory_bytes() == sum(
        getattr(retriever.matrix, name).nbytes for name in ("data", "indices", "indptr")
    )


def test_microbenchmark_reports_functional_checks_and_raw_samples() -> None:
    from scripts.benchmark_tfidf import benchmark

    result = benchmark(documents=12, repeats=2)
    assert result["documents"] == 12
    assert result["environment"]["scipy"]
    assert [case["nonzero_matches"] for case in result["cases"]] == [1, 1, 12, 0, 1, 12]
    assert [case["allowed_ids_count"] for case in result["cases"]] == [None] * 4 + [4, 4]
    for case in result["cases"]:
        assert case["same_ids"]
        assert case["max_absolute_score_difference"] <= 1e-7
        for timing in case["timings"].values():
            assert len(timing["samples_ms"]) == 2
            assert 0 <= timing["p50_ms"] <= timing["p95_ms"]
    for name in ["documents", "repeats"]:
        with pytest.raises(ValueError, match="must be positive"):
            benchmark(**{name: 0})
