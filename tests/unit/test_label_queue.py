"""Review queues must use actual clustering signals and a reproducible population."""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sqlalchemy import event, select

from newstrace.clustering.online import OnlineClusterer
from newstrace.config import get_settings
from newstrace.evaluation.label_queue import build_label_queue
from newstrace.models import Article, EmbeddingRecord, StoryCluster
from newstrace.representations.embedder import cache_key, to_blob

T0 = datetime(2026, 12, 1, tzinfo=UTC)
MODEL = "hashing-ngram-v1-2"


def article(session, aid, *, when=T0, topic="science", duplicate=False, title=None):
    a = Article(
        id=aid,
        url=f"https://news.example/{aid}",
        canonical_url=f"https://news.example/{aid}",
        title=title or "Northwind Labs releases Atlas model",
        excerpt="Northwind Labs reported a launch.",
        source_domain="news.example",
        published_at=when,
        topic=topic,
        is_near_duplicate=duplicate,
        normalized_text_hash=f"text-{aid}",
        normalized_title_hash=f"title-{aid}",
    )
    session.add(a)
    session.flush()
    return a


def embedding(session, a, vector=(1.0, 0.0), *, model=MODEL, fit="identity", key=None):
    v = np.array(vector, dtype=np.float32)
    r = EmbeddingRecord(
        article_id=a.id,
        model_name=model,
        method="full",
        dimension=len(v),
        fit_version=fit,
        cache_key=key or cache_key(a.body_text, model, get_settings().preprocessing_version),
        vector_blob=to_blob(v),
    )
    session.add(r)
    session.flush()
    return r


def config(**kwargs):
    return get_settings().model_copy(
        update={
            "cluster_threshold_hashing": 0.7,
            "cluster_threshold": 0.95,
            "cluster_title_overlap_weight": 0.12,
            "cluster_entity_overlap_weight": 0.08,
            "cluster_time_gap_weight": 0.05,
            "cluster_window_hours": 48,
            **kwargs,
        }
    )


def script():
    spec = importlib.util.spec_from_file_location(
        "label_queue_cli", Path(__file__).parents[2] / "scripts/build_label_queue.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pair_matches_real_singleton_story_score_and_uses_stored_model(session, monkeypatch):
    a = article(session, 1)
    b = article(session, 2, when=T0 + timedelta(hours=24))
    embedding(session, a, (4, 0))
    embedding(session, b, (3, 4))
    settings = config()
    # No encoder initialization/download is needed to select a stored model's threshold.
    import newstrace.representations.embedder as encoder

    monkeypatch.setattr(encoder, "get_embedder", Mock(side_effect=AssertionError("encoder used")))
    queue = build_label_queue(session, settings=settings, band=1)
    pair = queue.pairs[0]
    cluster = StoryCluster(
        id=99,
        centroid_blob=to_blob(np.array([4, 0], dtype=np.float32)),
        centroid_dimension=2,
        first_published_at=T0,
        last_published_at=T0,
        extra={
            "title_tokens": sorted(OnlineClusterer.article_features(a)[0]),
            "entities": sorted(OnlineClusterer.article_features(a)[1]),
        },
    )
    expected = OnlineClusterer(session, settings=settings, threshold=0.7).score(
        b, np.array([3, 4], dtype=np.float32), cluster
    )
    assert pair.score == pytest.approx(expected)
    assert pair.cosine == pytest.approx(0.6)
    assert pair.entity_overlap == pair.title_overlap == 1
    assert pair.gap_days == 1
    assert queue.audit["threshold"] == 0.7
    assert session.get(StoryCluster, 99) is None


def test_population_window_topics_and_undated_rules(session):
    for aid, hours, topic, duplicate, embedded in [
        (1, 0, "science", False, True),
        (2, 48, "science", False, True),
        (3, 48.001, "science", False, True),
        (4, 0, "politics", False, True),
        (5, 0, None, False, True),
        (6, None, "science", False, True),
        (7, 0, "science", True, True),
        (8, 0, "science", False, False),
    ]:
        a = article(
            session,
            aid,
            when=T0 + timedelta(hours=hours) if hours is not None else None,
            topic=topic,
            duplicate=duplicate,
        )
        if embedded:
            embedding(session, a)
    queue = build_label_queue(session, settings=config(), limit=100, band=1)
    pairs = {(p.article_a_id, p.article_b_id) for p in queue.pairs}
    assert pairs == {(1, 2), (1, 5), (2, 3), (2, 5), (4, 5)}
    assert queue.audit["original_articles"] == 7
    assert queue.audit["missing_embeddings"] == queue.audit["undated_embedded_articles"] == 1
    assert queue.audit["eligible_articles"] == 5


def test_ranking_matches_exhaustive_oracle_before_rounding_and_stays_bounded(session, monkeypatch):
    rng = np.random.default_rng(17)
    matrix = rng.normal(size=(35, 2)).astype(np.float32)
    for aid in reversed(range(1, 36)):
        embedding(session, article(session, aid), matrix[aid - 1])
    settings = config(cluster_title_overlap_weight=0, cluster_entity_overlap_weight=0)
    from newstrace.evaluation import label_queue as module

    original_push, original_replace = module.heapq.heappush, module.heapq.heapreplace
    observed = []

    def push(heap, entry):
        original_push(heap, entry)
        observed.append(len(heap))

    def replace(heap, entry):
        original_replace(heap, entry)
        observed.append(len(heap))

    monkeypatch.setattr(module.heapq, "heappush", push)
    monkeypatch.setattr(module.heapq, "heapreplace", replace)
    queue = build_label_queue(session, settings=settings, limit=7, band=1)
    oracle = []
    wide = matrix.astype(np.float64)
    for i in range(35):
        for j in range(i + 1, 35):
            cosine = float(
                np.dot(wide[i], wide[j]) / (np.linalg.norm(wide[i]) * np.linalg.norm(wide[j]))
            )
            score = min(1, max(0, cosine))
            oracle.append((abs(score - 0.7), i + 1, j + 1, score))
    oracle.sort()
    assert [(p.article_a_id, p.article_b_id) for p in queue.pairs] == [
        (r[1], r[2]) for r in oracle[:7]
    ]
    assert [p.score for p in queue.pairs] == pytest.approx([r[3] for r in oracle[:7]])
    assert max(observed) == queue.audit["peak_retained_pairs"] == 7
    assert queue.audit["pairs_in_band"] == queue.audit["pairs_scored"] == math.comb(35, 2)


def test_ties_use_canonical_article_ids_and_do_not_duplicate_pairs(session):
    for aid in [4, 3, 1, 2]:
        embedding(session, article(session, aid, when=T0 + timedelta(hours=5 - aid)))
    q = build_label_queue(session, settings=config(), limit=3, band=1)
    assert [(p.article_a_id, p.article_b_id) for p in q.pairs] == [(1, 2), (1, 3), (1, 4)]


@pytest.mark.parametrize(
    "limit,band", [(0, 0.1), (-2, 0.1), (2, -1), (2, float("nan")), (2, float("inf"))]
)
def test_bad_options_fail_before_database_access(limit, band):
    with pytest.raises(ValueError):
        build_label_queue(Mock(spec=[]), settings=config(), limit=limit, band=band)


@pytest.mark.parametrize(
    "damage,message",
    [
        ("stale", "Stale embedding"),
        ("nan", "Nonfinite"),
        ("empty", "shape"),
        ("wrong_size", "shape"),
        ("second_model", "Ambiguous"),
        ("dimension", "Ambiguous"),
    ],
)
def test_unusable_lineage_fails_instead_of_silently_sampling(session, damage, message):
    a = article(session, 1)
    r = embedding(session, a)
    if damage == "stale":
        a.excerpt = "Edited after embedding"
    elif damage == "nan":
        r.vector_blob = to_blob(np.array([float("nan"), 1], dtype=np.float32))
    elif damage == "empty":
        r.vector_blob = b""
    elif damage == "wrong_size":
        r.vector_blob = b"bad"
    elif damage == "second_model":
        embedding(session, a, model="other-model")
    elif damage == "dimension":
        embedding(session, article(session, 2), (1, 2, 3))
    session.flush()
    with pytest.raises(ValueError, match=message):
        build_label_queue(session, settings=config())


def test_explicit_model_excludes_other_lineages_and_uses_its_threshold(session):
    for aid in [1, 2]:
        a = article(session, aid)
        embedding(session, a)
        embedding(session, a, (1, 2, 3), model="trained-model")
    q = build_label_queue(session, settings=config(), model_name="trained-model", band=1)
    assert len(q.pairs) == 1
    assert q.audit["model_name"] == "trained-model"
    assert q.audit["dimension"] == 3
    assert q.audit["threshold"] == 0.95


def test_no_embeddings_missing_model_and_no_candidates_are_distinct(session):
    with pytest.raises(ValueError, match="No full embeddings"):
        build_label_queue(session, settings=config())
    embedding(session, article(session, 1))
    with pytest.raises(ValueError, match="No full embeddings"):
        build_label_queue(session, settings=config(), model_name="absent")
    q = build_label_queue(session, settings=config())
    assert q.pairs == []
    assert q.audit["pairs_scored"] == q.audit["pairs_in_band"] == 0


def test_cli_exports_auditable_scores_blank_labels_and_no_database_writes(
    session, tmp_path, monkeypatch, capsys
):
    for aid in [1, 2, 3]:
        a = article(session, aid, title="=Northwind Labs launch")
        embedding(session, a)
    session.commit()
    from newstrace.db import get_session_factory

    cli = script()
    monkeypatch.setattr(cli, "get_settings", lambda: config())
    output = tmp_path / "pairs.csv"
    statements = []
    engine = session.get_bind()

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.strip().split()[0].upper())

    event.listen(engine, "before_cursor_execute", capture)
    try:
        assert cli.main(["--limit", "2", "--band", "1", "--output", str(output)]) == 0
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert set(statements) == {"SELECT"}
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    audit = json.loads(output.with_suffix(".csv.audit.json").read_text())
    assert len(rows) == audit["pairs_selected"] == 2
    assert audit["threshold"] == 0.7
    assert audit["pairs_in_band"] == 3
    assert all(row["same_story"] == row["reviewer"] == row["notes"] == "" for row in rows)
    assert all(row["title_a"].startswith("'=") for row in rows)
    assert float(rows[0]["score"]) == round(audit["pairs"][0]["score"], 6)
    assert "cannot estimate" in capsys.readouterr().out
    with get_session_factory()() as cold:
        assert list(cold.scalars(select(StoryCluster))) == []


def test_cli_invalid_options_never_open_database_and_stale_input_never_writes_output(
    session, tmp_path, monkeypatch
):
    cli = script()
    scope = Mock(side_effect=AssertionError("database opened"))
    monkeypatch.setattr(cli, "session_scope", scope)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--band", "nan"])
    assert exc.value.code == 2
    scope.assert_not_called()
    from newstrace.db import session_scope

    monkeypatch.setattr(cli, "session_scope", session_scope)
    a = article(session, 1)
    embedding(session, a)
    a.excerpt = "changed"
    session.commit()
    target = tmp_path / "pairs.csv"
    target.write_text("existing reviewer work\n")
    assert cli.main(["--output", str(target)]) == 1
    assert target.read_text() == "existing reviewer work\n"
    assert not target.with_suffix(".csv.audit.json").exists()


def test_full_precision_ranking_precedes_display_rounding(session):
    # Both scores display as 0.700000, but the higher-ID pair is closer.
    embedding(session, article(session, 1), (1, 0))
    for aid, cosine in [(2, 0.7000004), (3, 0.7000001)]:
        embedding(session, article(session, aid), (cosine, math.sqrt(1 - cosine**2)))
    q = build_label_queue(
        session,
        settings=config(cluster_title_overlap_weight=0, cluster_entity_overlap_weight=0),
        band=0.000001,
        limit=1,
    )
    assert [(p.article_a_id, p.article_b_id) for p in q.pairs] == [(1, 3)]
    assert q.audit["pairs_in_band"] == 2


def test_zero_band_includes_exact_threshold_and_zero_vector_uses_real_cosine_rule(session):
    embedding(session, article(session, 1), (0, 0))
    embedding(session, article(session, 2), (1, 0))
    q = build_label_queue(
        session,
        settings=config(
            cluster_threshold_hashing=0,
            cluster_title_overlap_weight=0,
            cluster_entity_overlap_weight=0,
        ),
        band=0,
    )
    assert len(q.pairs) == 1
    assert q.pairs[0].score == q.pairs[0].cosine == q.pairs[0].distance == 0


def test_cli_all_undated_exports_empty_queue_with_measured_exclusions(session, tmp_path):
    embedding(session, article(session, 1, when=None))
    embedding(session, article(session, 2, when=None))
    session.commit()
    cli = script()
    target = tmp_path / "empty.csv"
    assert cli.main(["--output", str(target)]) == 0
    with target.open(newline="") as handle:
        reader = csv.DictReader(handle)
        assert list(reader) == []
        assert "same_story" in reader.fieldnames
    audit = json.loads(target.with_suffix(".csv.audit.json").read_text())
    assert audit["undated_embedded_articles"] == 2
    assert audit["eligible_articles"] == audit["pairs_scored"] == audit["pairs_selected"] == 0
    assert datetime.fromisoformat(audit["generated_at"]).tzinfo is not None


def test_cli_invalid_output_path_returns_readable_failure(capsys):
    assert script().main(["--output", "."]) == 1
    assert "Label queue failed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "older_topic,newer_topic,eligible",
    [
        ("", "science", False),
        ("science", "", True),
        (None, "science", True),
        ("science", None, True),
    ],
)
def test_topic_eligibility_matches_incoming_article_filter(
    session, older_topic, newer_topic, eligible
):
    embedding(session, article(session, 1, topic=older_topic))
    embedding(session, article(session, 2, topic=newer_topic, when=T0 + timedelta(hours=1)))
    q = build_label_queue(session, settings=config(), band=1)
    assert len(q.pairs) == int(eligible)
