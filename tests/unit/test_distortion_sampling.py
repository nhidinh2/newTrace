"""Compression diagnostics must measure distinct pairs and disclose coverage."""

from itertools import combinations

import numpy as np
import pytest

from newstrace.representations.projection import (
    cosine_distortion,
    pairwise_distortion,
)


def test_two_rows_always_measure_the_only_pair() -> None:
    original = np.array([[1, 0], [0, 1]], dtype=np.float32)
    projected = np.array([[1, 0], [1, 0]], dtype=np.float32)
    for seed in range(10):
        distance = pairwise_distortion(original, projected, rng=np.random.default_rng(seed))
        cosine = cosine_distortion(original, projected, rng=np.random.default_rng(seed))
        assert distance["mean_abs_distortion"] == pytest.approx(1)
        assert distance["pairs_sampled"] == distance["pairs_evaluated"] == 1
        assert cosine["mean_abs_cosine_error"] == pytest.approx(1)
        assert cosine["cosine_pairs_sampled"] == 1


@pytest.mark.parametrize("n,budget", [(0, 5), (1, 5), (2, 5), (8, 100), (100, 13), (10**9, 100)])
def test_pair_sampling_is_unique_bounded_and_repeatable(n: int, budget: int) -> None:
    from newstrace.representations.projection import _sample_pairs

    a, b = _sample_pairs(n, budget, np.random.default_rng(17))
    c, d = _sample_pairs(n, budget, np.random.default_rng(17))
    assert np.array_equal(a, c) and np.array_equal(b, d)
    assert len(a) == min(budget, n * (n - 1) // 2)
    assert np.all((b >= 0) & (b < a) & (a < n))
    assert len(set(zip(a, b, strict=True))) == len(a)
    if n < 10:
        assert {(int(j), int(i)) for i, j in zip(a, b, strict=True)} == set(
            combinations(range(n), 2)
        )


def test_zero_distance_pairs_are_excluded_and_disclosed() -> None:
    original = np.array([[0, 0], [0, 0], [1, 0]], dtype=np.float32)
    projected = np.array([[0, 0], [2, 0], [2, 0]], dtype=np.float32)
    result = pairwise_distortion(original, projected, rng=np.random.default_rng(0))
    assert result["pairs_sampled"] == 3
    assert result["pairs_evaluated"] == 2
    assert result["zero_distance_pairs"] == 1
    assert result["max_zero_distance_projected_distance"] == 2
    assert result["mean_abs_distortion"] == 1


@pytest.mark.parametrize("n", [0, 1, 3])
def test_no_evaluable_distances_have_explicit_zero_coverage(n: int) -> None:
    x = np.zeros((n, 2), dtype=np.float32)
    result = pairwise_distortion(x, x, rng=np.random.default_rng(0))
    assert result["pairs_evaluated"] == 0
    assert result["zero_distance_pairs"] == n * (n - 1) // 2
    assert result["mean_abs_distortion"] == 0


@pytest.mark.parametrize("diagnostic", [pairwise_distortion, cosine_distortion])
@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_invalid_sample_budgets_raise(diagnostic, budget) -> None:
    x = np.eye(3, dtype=np.float32)
    with pytest.raises(ValueError, match="sample_pairs"):
        diagnostic(x, x, rng=np.random.default_rng(0), sample_pairs=budget)


@pytest.mark.parametrize("diagnostic", [pairwise_distortion, cosine_distortion])
@pytest.mark.parametrize("bad", [np.ones((2, 2)), np.ones(3), np.full((3, 2), np.nan)])
def test_misaligned_or_invalid_matrices_raise(diagnostic, bad) -> None:
    with pytest.raises(ValueError):
        diagnostic(np.eye(3, dtype=np.float32), bad, rng=np.random.default_rng(0))


def test_distance_metrics_match_exhaustive_oracle() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(9, 4)).astype(np.float32)
    y = rng.normal(size=(9, 2)).astype(np.float32)
    errors = [
        abs(
            np.linalg.norm(y[i].astype(float) - y[j]) / np.linalg.norm(x[i].astype(float) - x[j])
            - 1
        )
        for i, j in combinations(range(9), 2)
    ]
    result = pairwise_distortion(x, y, rng=rng)
    assert result["mean_abs_distortion"] == pytest.approx(np.mean(errors))
    assert result["p95_abs_distortion"] == pytest.approx(np.percentile(errors, 95))
    assert result["max_abs_distortion"] == pytest.approx(max(errors))


def test_large_float32_vectors_do_not_overflow_diagnostics() -> None:
    x = np.array([[1e30, 0], [0, 1e30]], dtype=np.float32)
    y = x * np.float32(2)
    distance = pairwise_distortion(x, y, rng=np.random.default_rng(0))
    cosine = cosine_distortion(x, y, rng=np.random.default_rng(0))
    assert distance["mean_ratio"] == pytest.approx(2)
    assert distance["mean_abs_distortion"] == pytest.approx(1)
    assert cosine["mean_abs_cosine_error"] == pytest.approx(0)
    assert all(np.isfinite(value) for value in distance.values())


def test_cosine_matches_exhaustive_oracle_with_zero_vectors() -> None:
    x = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    y = np.array([[0, 0], [1, 0], [1, 0]], dtype=np.float32)
    result = cosine_distortion(x, y, rng=np.random.default_rng(0))
    assert result["mean_abs_cosine_error"] == pytest.approx(1 / 3)
    assert result["p95_abs_cosine_error"] == pytest.approx(0.9)
    assert result["cosine_pairs_sampled"] == 3
