#!/usr/bin/env python3
"""Compare complete timelines with the pre-index implementation, offline.

Timing samples exclude input generation, equivalence checks and tracemalloc.
Peak traced Python allocations are measured in a separate run, including the
returned timeline. These synthetic workloads do not measure news quality or
predict production latency. No database, model or network access is required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from newstrace.clustering.labeling import split_sentences
from newstrace.models import Article, StoryCluster
from newstrace.stories import (
    StoryArticles,
    TimelineEntry,
    build_timeline,
    publication_time_or_last,
    sentence_is_new,
)
from newstrace.utils import ensure_utc, token_set, truncate

WORKLOADS = ("sparse", "common_heavy", "repeated")


def linear_timeline(
    bundle: StoryArticles, *, include_duplicates: bool = True
) -> list[TimelineEntry]:
    """Frozen baseline loop: compare against every accepted prior token set."""
    entries: list[TimelineEntry] = []
    seen: list[set[str]] = []
    first_independent_seen = False
    for article in sorted(
        bundle.articles,
        key=lambda a: (publication_time_or_last(a), a.is_near_duplicate, a.id),
    ):
        if article.is_near_duplicate and not include_duplicates:
            continue
        new_sentences: list[str] = []
        repeated: list[str] = []
        if not article.is_near_duplicate:
            for sentence in split_sentences(article.body_text):
                if sentence_is_new(sentence, seen):
                    new_sentences.append(truncate(sentence, 320))
                    seen.append(token_set(sentence))
                else:
                    repeated.append(truncate(sentence, 320))
        is_first = not article.is_near_duplicate and not first_independent_seen
        first_independent_seen |= is_first
        entries.append(
            TimelineEntry(
                article=article,
                published_at=ensure_utc(article.published_at),
                similarity=bundle.similarity_by_article.get(article.id, 0.0),
                is_near_duplicate=bool(article.is_near_duplicate),
                duplicate_of_article_id=article.duplicate_of_article_id,
                new_sentences=new_sentences,
                repeated_sentences=repeated,
                is_first_report=is_first,
            )
        )
    return entries


def synthetic_story(workload: str, reports: int, seed: int) -> StoryArticles:
    """Four sentences per report, with a seeded input permutation."""
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload: {workload}")
    articles = []
    for i in range(reports):
        sentences = []
        for j in range(4):
            identity = (i * 4 + j) % 20 if workload == "repeated" else i * 4 + j
            if workload == "common_heavy":
                sentence = "The company said its latest results show " + " ".join(
                    f"unique{identity}part{k}" for k in range(3)
                )
            else:
                sentence = " ".join(f"Unique{identity}part{k}" for k in range(6))
            sentences.append(sentence + ".")
        articles.append(
            Article(
                id=i + 1,
                title="",
                description=" ".join(sentences),
                published_at=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=i),
                is_near_duplicate=False,
            )
        )
    random.Random(seed).shuffle(articles)
    return StoryArticles(story=StoryCluster(id=1), articles=articles)


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def benchmark(reports: int, repeats: int, seed: int) -> dict[str, Any]:
    if reports < 1 or repeats < 1:
        raise ValueError("reports and repeats must be positive")
    results = []
    for workload in WORKLOADS:
        bundle = synthetic_story(workload, reports, seed)
        expected = linear_timeline(bundle)
        actual = build_timeline(bundle)
        if actual != expected:
            raise RuntimeError(f"timeline equivalence failed for {workload}")
        samples: dict[str, list[float]] = {"linear": [], "indexed": []}
        runners: dict[str, Callable[[StoryArticles], list[TimelineEntry]]] = {
            "linear": linear_timeline,
            "indexed": build_timeline,
        }
        # Both paths are warm; alternate order to avoid always favouring one.
        for repeat in range(repeats):
            names = ("linear", "indexed") if repeat % 2 == 0 else ("indexed", "linear")
            for name in names:
                start = time.perf_counter()
                measured = runners[name](bundle)
                elapsed = time.perf_counter() - start
                if measured != expected:
                    raise RuntimeError(f"timed output changed for {workload}/{name}")
                samples[name].append(elapsed)
                del measured
        measurements = {}
        for name, runner in runners.items():
            tracemalloc.start()
            try:
                measured = runner(bundle)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            if measured != expected:
                raise RuntimeError(f"memory-run output changed for {workload}/{name}")
            del measured
            measurements[name] = {
                "seconds": samples[name],
                "median_seconds": statistics.median(samples[name]),
                "peak_traced_python_bytes": peak,
            }
        results.append(
            {
                "workload": workload,
                "input_sha256": _fingerprint(
                    [(a.id, a.body_text, a.published_at.isoformat()) for a in bundle.articles]
                ),
                "output_sha256": _fingerprint(
                    [(e.article.id, e.new_sentences, e.repeated_sentences) for e in actual]
                ),
                "reports": reports,
                "sentences": reports * 4,
                "accepted_sentences": sum(len(e.new_sentences) for e in actual),
                "equivalent": True,
                **measurements,
            }
        )
    root = Path(__file__).resolve().parents[1]
    return {
        "schema_version": 1,
        "kind": "synthetic_timeline_microbenchmark",
        "python": sys.version,
        "platform": platform.platform(),
        "seed": seed,
        "repeats": repeats,
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in (
                "src/newstrace/stories.py",
                "src/newstrace/novelty.py",
                "scripts/benchmark_timeline.py",
            )
        },
        "note": "Synthetic data; local timings and traced Python allocations, not news quality, "
        "RSS, UI render time or production latency. Common-heavy inputs can remain quadratic.",
        "results": results,
    }


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=_positive, default=250)
    parser.add_argument("--repeats", type=_positive, default=3)
    parser.add_argument("--seed", type=int, default=549)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.reports, args.repeats, args.seed), indent=2))


if __name__ == "__main__":
    main()
