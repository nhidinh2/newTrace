"""Bootstrap resampling must scale without changing the statistical protocol."""

from __future__ import annotations

import numpy as np
import pytest

from newstrace.evaluation import retrieval


def _reference(values, *, iterations=37, confidence=0.95, seed=549):
    """The original all-at-once calculation, only used for small test arrays."""
    array = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(array), size=(iterations, len(array)))
    means = array[draws].mean(axis=1)
    tail = (1 - confidence) * 50
    return {
        "mean": float(array.mean()),
        "lo": float(np.percentile(means, tail)),
        "hi": float(np.percentile(means, 100 - tail)),
        "n": float(len(array)),
    }


@pytest.mark.parametrize("size", [2, 3, 8, 17, 18, 19, 53])
@pytest.mark.parametrize("seed", [0, 549])
@pytest.mark.parametrize("confidence", [0.8, 0.95])
def test_batched_intervals_match_original_resamples(monkeypatch, size, seed, confidence):
    # Exercise complete batches, final short batches and a population larger
    # than the draw budget. Odd sizes also detect lost RNG buffer values.
    monkeypatch.setattr(retrieval, "_BOOTSTRAP_MAX_DRAW_ELEMENTS", 18, raising=False)
    values = np.random.default_rng(41).uniform(-1, 1, size=size)
    expected = _reference(values, seed=seed, confidence=confidence)
    actual = retrieval.bootstrap_mean_ci(values, iterations=37, seed=seed, confidence=confidence)
    assert actual == pytest.approx(expected, abs=1e-14, rel=1e-14)
    assert actual == retrieval.bootstrap_mean_ci(
        values, iterations=37, seed=seed, confidence=confidence
    )


@pytest.mark.parametrize("size", [3, 18, 19, 71])
def test_every_random_draw_allocation_is_bounded(monkeypatch, size):
    budget = 18
    iterations = 11
    original_rng = np.random.default_rng
    allocations = []

    class GuardedGenerator:
        def __init__(self, seed):
            self.generator = original_rng(seed)

        def integers(self, low, high, *, size):
            count = int(np.prod(size))
            assert count <= budget, "bootstrap allocated the full resample matrix"
            allocations.append(count)
            return self.generator.integers(low, high, size=size)

    monkeypatch.setattr(retrieval, "_BOOTSTRAP_MAX_DRAW_ELEMENTS", budget, raising=False)
    monkeypatch.setattr(retrieval.np.random, "default_rng", GuardedGenerator)
    interval = retrieval.bootstrap_mean_ci(np.linspace(0, 1, size), iterations=iterations)
    assert interval["n"] == size
    assert sum(allocations) == size * iterations, "every replicate needs n draws with replacement"


def test_default_budget_bounds_realistic_query_population(monkeypatch):
    original_rng = np.random.default_rng
    allocations = []

    class GuardedGenerator:
        def __init__(self, seed):
            self.generator = original_rng(seed)

        def integers(self, low, high, *, size):
            count = int(np.prod(size))
            assert count <= 262_144
            allocations.append(count)
            return self.generator.integers(low, high, size=size)

    monkeypatch.setattr(retrieval.np.random, "default_rng", GuardedGenerator)
    interval = retrieval.bootstrap_mean_ci(np.linspace(0, 1, 100_000), iterations=13)
    assert interval["lo"] < 0.5 < interval["hi"]
    assert sum(allocations) == 1_300_000


def test_paired_intervals_keep_query_alignment_across_batches(monkeypatch):
    monkeypatch.setattr(retrieval, "_BOOTSTRAP_MAX_DRAW_ELEMENTS", 18, raising=False)
    baseline = [{"query": str(i), "ndcg_at_10": i / 60} for i in range(53)]
    rows = [{"query": str(i), "ndcg_at_10": i / 60 - 0.1} for i in reversed(range(53))]
    actual = retrieval.bootstrap_intervals(rows, baseline_rows=baseline, iterations=37)
    delta = actual["ndcg_at_10_delta"]
    assert delta["n"] == 53
    assert delta["mean"] == pytest.approx(-0.1)
    assert delta["lo"] == pytest.approx(-0.1)
    assert delta["hi"] == pytest.approx(-0.1)
    assert delta["crosses_zero"] == 0
    assert actual["ndcg_at_10"] == pytest.approx(_reference([r["ndcg_at_10"] for r in rows]))


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
@pytest.mark.parametrize("values", [[], [0.5], [0.2, 0.8]])
def test_invalid_iteration_counts_are_rejected_before_degenerate_cases(iterations, values):
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        retrieval.bootstrap_mean_ci(values, iterations=iterations)


@pytest.mark.parametrize("confidence", [0, 1, -0.1, 1.1, np.nan, np.inf])
@pytest.mark.parametrize("values", [[], [0.5], [0.2, 0.8]])
def test_invalid_confidence_is_rejected_before_degenerate_cases(confidence, values):
    with pytest.raises(ValueError, match="confidence must be finite and strictly between 0 and 1"):
        retrieval.bootstrap_mean_ci(values, confidence=confidence)


@pytest.mark.parametrize("values", [[np.nan], [0.5, np.inf], [[0.2, 0.8]]])
def test_invalid_observations_are_rejected(values):
    with pytest.raises(ValueError, match="values must be a finite one-dimensional sequence"):
        retrieval.bootstrap_mean_ci(values)


def test_empty_interval_collection_still_validates_controls():
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        retrieval.bootstrap_intervals([], iterations=0)


def test_single_resample_and_numpy_integer_count(monkeypatch):
    monkeypatch.setattr(retrieval, "_BOOTSTRAP_MAX_DRAW_ELEMENTS", 18, raising=False)
    values = np.linspace(0, 1, 53)
    assert retrieval.bootstrap_mean_ci(values, iterations=np.int64(1)) == pytest.approx(
        _reference(values, iterations=1)
    )
