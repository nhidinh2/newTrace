"""Pair-count oracles, bounded witnesses and real benchmark artifact plumbing."""

from __future__ import annotations

import itertools
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from newstrace.config import get_settings
from newstrace.evaluation import cluster_bench
from newstrace.evaluation.cluster_bench import BenchDocument, ClusterBenchConfig, render_table
from newstrace.evaluation.cluster_errors import analyze_cluster_errors
from newstrace.evaluation.clustering import evaluate_clustering


@pytest.mark.parametrize("seed", range(20))
def test_counts_match_enumerated_pairs_and_witnesses(seed: int) -> None:
    rng = random.Random(seed)
    truth = {item: rng.randrange(-2, 5) for item in range(30)}
    predicted = {item: rng.randrange(-3, 5) for item in truth}
    predicted[1000] = 999
    analysis = analyze_cluster_errors(truth, predicted)
    counts = {
        "true_positive_pairs": 0,
        "false_positive_pairs": 0,
        "false_negative_pairs": 0,
        "true_negative_pairs": 0,
    }
    for a, b in itertools.combinations(truth, 2):
        same_gold, same_prediction = truth[a] == truth[b], predicted[a] == predicted[b]
        name = {
            (True, True): "true_positive_pairs",
            (False, True): "false_positive_pairs",
            (True, False): "false_negative_pairs",
            (False, False): "true_negative_pairs",
        }[same_gold, same_prediction]
        counts[name] += 1
    assert {key: analysis[key] for key in counts} == counts
    assert sum(counts.values()) == 30 * 29 // 2
    assert analysis["ignored_unlabelled_predictions"] == 1
    metrics = evaluate_clustering(truth, predicted)
    assert metrics.pairwise_precision == pytest.approx(
        counts["true_positive_pairs"] / analysis["predicted_positive_pairs"]
    )
    assert metrics.pairwise_recall == pytest.approx(
        counts["true_positive_pairs"] / analysis["gold_positive_pairs"]
    )
    for kind, labels, other in (("splits", truth, predicted), ("merges", predicted, truth)):
        expected = []
        for label in {labels[i] for i in truth}:
            members = [i for i in truth if labels[i] == label]
            error_pairs = sum(other[a] != other[b] for a, b in itertools.combinations(members, 2))
            if error_pairs:
                expected.append((label, error_pairs))
        expected.sort(key=lambda pair: (-pair[1], pair[0]))
        assert [(g["label"], g["error_pairs"]) for g in analysis[kind]] == expected[:5]
        for group in analysis[kind]:
            a, b = group["witness_item_ids"]
            assert labels[a] == labels[b] == group["label"]
            assert other[a] != other[b]
            for partition in group["partitions"]:
                members = sorted(
                    i
                    for i in truth
                    if labels[i] == group["label"] and other[i] == partition["label"]
                )
                assert partition["sample_item_ids"] == members[:3]
                assert partition["items"] == len(members)
                assert partition["omitted_items"] == max(0, len(members) - 3)
    shuffled = list(truth)
    rng.shuffle(shuffled)
    assert analyze_cluster_errors({i: truth[i] for i in shuffled}, predicted) == analysis


@pytest.mark.parametrize("size", [0, 1, 4])
@pytest.mark.parametrize("single_cluster", [False, True])
def test_perfect_and_empty_populations(size: int, single_cluster: bool) -> None:
    truth = {i: 0 if single_cluster else i for i in range(size)}
    analysis = analyze_cluster_errors(truth, truth)
    assert analysis["items"] == size
    assert analysis["false_positive_pairs"] == analysis["false_negative_pairs"] == 0
    assert analysis["splits"] == analysis["merges"] == []
    assert analysis["split_story_count"] == analysis["merged_cluster_count"] == 0


def test_missing_predictions_cannot_silently_remove_difficult_items() -> None:
    with pytest.raises(ValueError, match="missing predictions for 1 of 2"):
        analyze_cluster_errors({1: 1, 2: 1}, {1: 1})


@pytest.mark.parametrize("split", [False, True])
def test_large_error_population_has_exact_counts_and_bounded_examples(split: bool) -> None:
    truth = {i: i if not split else 0 for i in range(10_000)}
    predicted = {i: 0 if not split else i for i in truth}
    audit = analyze_cluster_errors(truth, predicted)
    kind, count = (
        ("splits", "false_negative_pairs") if split else ("merges", "false_positive_pairs")
    )
    assert audit[count] == 49_995_000
    group = audit[kind][0]
    assert len(group["partitions"]) == 5
    assert group["omitted_partitions"] == 9_995
    assert group["witness_item_ids"] == [0, 1]


def test_group_ties_partition_ties_and_member_samples_are_bounded() -> None:
    # Six gold stories, each split across six prediction cells, four items/cell.
    truth, predicted = {}, {}
    for story in range(6):
        for partition in range(6):
            for member in range(4):
                item = story * 24 + partition * 4 + member
                truth[item] = story
                predicted[item] = story * 6 + partition
    audit = analyze_cluster_errors(truth, predicted)
    assert audit["split_story_count"] == 6
    assert audit["omitted_split_stories"] == 1
    assert [g["label"] for g in audit["splits"]] == list(range(5))
    assert [p["label"] for p in audit["splits"][0]["partitions"]] == list(range(5))
    assert audit["splits"][0]["partitions"][0] == {
        "label": 0,
        "items": 4,
        "sample_item_ids": [0, 1, 2],
        "omitted_items": 1,
    }


def _documents() -> list[BenchDocument]:
    return [
        BenchDocument(
            doc_id=f"opaque-{i}",
            title="[click](https://example.org)|<script>\n" + "x" * 350,
            text="Body",
            published_at=datetime(2020, 1, 1, tzinfo=UTC) + timedelta(hours=i),
            source="<img src=x> | source",
            cluster="gold-a" if i < 3 else "gold-b",
        )
        for i in range(5)
    ]


def test_score_reuses_assignments_and_exports_original_document_identity(monkeypatch) -> None:
    documents = _documents()
    predictions = {1: 10, 2: 10, 3: 20, 4: 20, 5: 30}
    calls = []

    def stream(*args, **kwargs):
        calls.append(1)
        return predictions, 2.0

    monkeypatch.setattr(cluster_bench, "cluster_stream", stream)
    args = (documents, np.zeros((5, 4)), 0.7, get_settings(), ClusterBenchConfig())
    plain = cluster_bench._score(*args)
    explained = cluster_bench._score(*args, explain=True)
    assert len(calls) == 2
    audit = explained.pop("error_analysis")
    assert explained == plain
    assert audit["true_positive_pairs"] == 1
    assert audit["false_positive_pairs"] == 1
    assert audit["false_negative_pairs"] == 3
    doc = audit["documents"][0]
    assert doc["doc_id"] == "opaque-0"
    assert doc["gold_label"] == "gold-a"
    assert doc["gold_label_id"] == 0
    assert doc["item_id"] == 1 and doc["predicted_label"] == 10
    assert doc["published_at"] == documents[0].published_at.isoformat()
    assert doc["title_preview"] == documents[0].title[:320] and doc["title_truncated"]
    explained.update(setting="shipped", error_analysis=audit)
    markdown = render_table({"results": [explained]})
    assert "1 false merges; 3 missed co-memberships" in markdown
    assert "<script>" not in markdown and "<img" not in markdown
    assert "[click](https://example.org)" not in markdown
    assert "&#124;" in markdown and "[truncated]" not in markdown
    assert "gold-a" in markdown
    historical = render_table({"results": [{"setting": "old", **plain}]})
    assert "Error analysis unavailable" in historical


def test_final_scoring_refuses_missing_assignments(monkeypatch) -> None:
    monkeypatch.setattr(cluster_bench, "cluster_stream", lambda *a, **kw: ({1: 1}, 1.0))
    with pytest.raises(ValueError, match="missing predictions for 4 of 5"):
        cluster_bench._score(
            _documents(), np.zeros((5, 4)), 0.7, get_settings(), ClusterBenchConfig(), explain=True
        )


@pytest.fixture
def benchmark_files(tmp_path: Path) -> Path:
    for split in ("dev", "test"):
        records = [
            {
                "id": f"{split}-{i}",
                "title": "Economic policy update" if i < 3 else "Volcano eruption report",
                "text": "bank interest rates inflation" if i < 3 else "volcano lava ash airport",
                "date": f"2020-01-01 0{i}:00:00",
                "source": f"source{i}",
                "lang": "eng",
                "cluster": "economy" if i < 3 else "volcano",
            }
            for i in range(5)
        ]
        (tmp_path / f"dataset.{split}.json").write_text(json.dumps(records), encoding="utf-8")
    return tmp_path


def test_real_benchmark_attaches_analysis_only_to_final_settings(
    benchmark_files, monkeypatch
) -> None:
    stream, analyze = cluster_bench.cluster_stream, cluster_bench._error_analysis
    stream_calls, analyses = [], []

    def track_stream(*args, **kwargs):
        result = stream(*args, **kwargs)
        stream_calls.append(result[0])
        return result

    def track_analysis(*args):
        analyses.append(args[2])
        return analyze(*args)

    monkeypatch.setattr(cluster_bench, "cluster_stream", track_stream)
    monkeypatch.setattr(cluster_bench, "_error_analysis", track_analysis)
    result = cluster_bench.run_cluster_bench(
        ClusterBenchConfig(
            data_dir=str(benchmark_files),
            thresholds=[0.3, 0.95],
        )
    )
    rows = result["results"]
    assert len(analyses) == len(rows)
    assert stream_calls[-len(rows) :] == analyses
    assert len(stream_calls) == len(rows) + 6  # three two-threshold dev sweeps
    assert all("error_analysis" not in row for row in result["dev_sweep"])
    for row, predictions in zip(rows, analyses, strict=True):
        audit = row["error_analysis"]
        expected = analyze_cluster_errors(
            cluster_bench._truth(
                cluster_bench.load_split(ClusterBenchConfig(data_dir=str(benchmark_files)), "test")
            ),
            predictions,
        )
        assert {k: v for k, v in audit.items() if k != "documents"} == expected
        assert (
            sum(
                audit[k]
                for k in (
                    "true_positive_pairs",
                    "false_positive_pairs",
                    "false_negative_pairs",
                    "true_negative_pairs",
                )
            )
            == 10
        )


def test_actual_cli_serializes_analysis_and_human_review_report(benchmark_files, tmp_path) -> None:
    from scripts.run_cluster_bench import main

    # Identical wording under different gold labels forces a real false merge;
    # the remaining volcano report demonstrates a split of that gold story.
    test_file = benchmark_files / "dataset.test.json"
    records = json.loads(test_file.read_text())
    for key in ("title", "text"):
        records[3][key] = records[0][key]
    test_file.write_text(json.dumps(records))
    out = tmp_path / "output"
    assert main(["--data-dir", str(benchmark_files), "--no-tune", "--artifacts-dir", str(out)]) == 0
    path = next(out.rglob("metrics.json"))
    metrics = json.loads(path.read_text())
    audit = metrics["results"][0]["error_analysis"]
    assert audit["schema_version"] == 1 and audit["items"] == 5
    assert audit["false_positive_pairs"] == 3
    assert audit["false_negative_pairs"] == 1
    assert audit["split_story_count"] == audit["merged_cluster_count"] == 1
    assert audit["documents"]
    identities = {doc["item_id"]: doc["doc_id"] for doc in audit["documents"]}
    for kind in ("splits", "merges"):
        assert all(item in identities for item in audit[kind][0]["witness_item_ids"])
    assert path.with_name("results.md").read_text() == render_table(metrics)
    assert "## Test split and merge errors" in path.with_name("results.md").read_text()
    assert metrics["dev_sweep"] == []


def test_cli_missing_predictions_fails_without_success_artifacts(
    benchmark_files, tmp_path, monkeypatch, capsys
) -> None:
    from scripts.run_cluster_bench import main

    monkeypatch.setattr(cluster_bench, "cluster_stream", lambda *a, **kw: ({}, 0.0))
    out = tmp_path / "output"
    assert main(["--data-dir", str(benchmark_files), "--no-tune", "--artifacts-dir", str(out)]) == 1
    assert "missing predictions for 5 of 5" in capsys.readouterr().out
    assert not out.exists()
