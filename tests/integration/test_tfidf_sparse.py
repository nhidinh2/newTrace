"""Verify sparse lexical scoring through the real API and experiment harnesses."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from newstrace.evaluation.beir import BeirConfig, run_beir
from newstrace.evaluation.systems import ExperimentConfig, run_experiment
from newstrace.ingestion.pipeline import IngestOptions, run_ingestion
from newstrace.retrieval.exact import ScoredHit, TfidfRetriever


def _dense_reference(self, query, *, k=10, allowed_ids=None):
    if k <= 0 or not self.article_ids or self.matrix.shape[1] == 0:
        return []
    query_vector = self.vectorizer.transform([query])
    scores = (self.matrix.tocsr() @ query_vector.T).toarray().ravel().astype(np.float32)
    # Full sort is intentionally independent of the production top-k helper.
    rows = np.lexsort((np.arange(len(self.article_ids)), -scores))
    rows = [
        row
        for row in rows
        if np.isfinite(scores[row])
        and scores[row] > 0
        and (allowed_ids is None or self.article_ids[int(row)] in allowed_ids)
    ][:k]
    return [
        ScoredHit(
            self.article_ids[int(row)],
            float(scores[row]),
            rank,
            "tfidf",
            {"tfidf": float(scores[row])},
        )
        for rank, row in enumerate(rows, start=1)
    ]


@pytest.mark.parametrize(
    "options",
    [
        {"query": "Atlas agent benchmark", "include_duplicates": True},
        {"query": "gigawatts demand", "source_domain": "gamma.example"},
        {"query": "unknownterm"},
        {"query": "Atlas benchmark", "one_per_story": True},
        {"query": "Atlas benchmark", "rerank_with_pagerank": True},
        {"query": "Atlas benchmark", "source_domain": "missing.example"},
    ],
)
def test_api_preserves_results_filters_and_reranking(api_client, monkeypatch, options) -> None:
    # Hold recency constant across the two real requests.
    monkeypatch.setattr(
        "newstrace.retrieval.rerank.utcnow", lambda: datetime(2026, 8, 20, tzinfo=UTC)
    )
    payload = {"method": "tfidf", "top_k": 5, **options}
    actual = api_client.post("/search", json=payload)
    assert actual.status_code == 200
    monkeypatch.setattr(TfidfRetriever, "search", _dense_reference)
    expected = api_client.post("/search", json=payload)
    assert expected.status_code == 200
    a, b = actual.json(), expected.json()
    a.pop("took_ms")
    b.pop("took_ms")
    assert a == b


def test_beir_metrics_ranked_documents_and_intervals_are_preserved(tmp_path, monkeypatch) -> None:
    root = tmp_path / "mini"
    (root / "qrels").mkdir(parents=True)
    texts = ["solar energy grid", "quantum model trial", "solar energy grid", "unrelated report"]
    (root / "corpus.jsonl").write_text(
        "".join(
            json.dumps({"_id": f"d{i}", "title": text, "text": text}) + "\n"
            for i, text in enumerate(texts)
        )
    )
    (root / "queries.jsonl").write_text(
        "".join(
            json.dumps({"_id": f"q{i}", "text": text}) + "\n"
            for i, text in enumerate(["solar grid", "quantum", "unknownterm"])
        )
    )
    (root / "qrels/test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq0\td0\t1\nq0\td2\t1\nq1\td1\t1\nq2\td3\t1\n"
    )
    config = BeirConfig(dataset="mini", data_dir=str(tmp_path), methods=["full"], top_k=2)
    actual = run_beir(config)
    monkeypatch.setattr(TfidfRetriever, "search", _dense_reference)
    expected = run_beir(config)
    assert actual["per_query"] == expected["per_query"]
    a = next(row for row in actual["results"] if row["method"] == "tfidf")
    b = next(row for row in expected["results"] if row["method"] == "tfidf")
    a.pop("p95_ms")
    b.pop("p95_ms")
    assert a == b


def test_local_experiment_artifacts_preserve_lexical_metrics(
    session, tmp_path, monkeypatch
) -> None:
    run_ingestion(session, IngestOptions(source="fixtures", index=True))
    config = ExperimentConfig(
        methods=["full"],
        max_queries=6,
        latency_repeats=1,
        include_pagerank=False,
        artifacts_dir=str(tmp_path / "sparse"),
    )
    actual = run_experiment(session, config)
    assert actual.status == "completed", actual.errors
    monkeypatch.setattr(TfidfRetriever, "search", _dense_reference)
    config.artifacts_dir = str(tmp_path / "reference")
    expected = run_experiment(session, config)
    assert expected.status == "completed", expected.errors
    for run in [actual, expected]:
        saved = json.loads((Path(run.artifact_path) / "metrics.json").read_text())
        assert saved["tfidf_baseline"] == run.metrics["tfidf_baseline"]
    a = actual.metrics["tfidf_baseline"]
    b = expected.metrics["tfidf_baseline"]
    assert a["retrieval"] == b["retrieval"]
    assert a["intervals"] == b["intervals"]
