"""Reviewer inputs fail closed and keep the scored population inspectable."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.evaluation import labels, report, systems
from newstrace.evaluation.labels import load_retrieval_judgments, read_retrieval_judgments
from newstrace.models import Article

HEADER = "query,article_id,relevance,reviewer,notes\n"


def write_labels(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "content",
    [
        "",
        HEADER,
        "query,article_id\nq,1\n",
        "query,article_id,relevance,relevance\nq,1,1,1\n",
        HEADER + "q,1,1,r,n,extra\n",
        HEADER + "q,1,1\n",
        HEADER + '"unterminated,1,1,r,n\n',
        HEADER + ",1,1,r,n\n",
        HEADER + "q,0,1,r,n\n",
        HEADER + "q,-2,1,r,n\n",
        HEADER + "q,1.5,1,r,n\n",
        HEADER + "q,1,,r,n\n",
        HEADER + "q,1,no,r,n\n",
        HEADER + "q,1,nan,r,n\n",
        HEADER + "q,1,inf,r,n\n",
        HEADER + "q,1,-inf,r,n\n",
        HEADER + "q,1,-1,r,n\n",
        HEADER + "q,1,0,r,n\n",
        HEADER + "q,1,1,r,n\nq,1,1,r,n\n",
        HEADER + "q,1,1,r,n\n q ,1,0,r,n\n",
    ],
)
def test_invalid_present_file_never_silently_skips(tmp_path: Path, content: str) -> None:
    path = write_labels(tmp_path / "labels.csv", content)
    with pytest.raises(ValueError, match="Invalid retrieval judgments"):
        read_retrieval_judgments(path)


def test_audit_uses_exact_bytes_and_keeps_zero_rows(tmp_path: Path) -> None:
    path = tmp_path / "labels.csv"
    raw = b'\xef\xbb\xbfquery,article_id,relevance\r\n"q, quoted",1,0.25\r\nother,2,0\r\n'
    path.write_bytes(raw)
    rows, audit = read_retrieval_judgments(path)
    assert rows == {"q, quoted": {1: 0.25}, "other": {2: 0.0}}
    assert audit == {
        "schema_version": 1,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": 2,
        "queries": 2,
        "positive_rows": 1,
        "zero_relevance_rows": 1,
        "relevance_policy": "binary: relevance > 0; zero is nonrelevant",
    }
    assert load_retrieval_judgments(path) == {"q, quoted": {1: 0.25}}


def test_only_absent_file_permits_fallback(tmp_path: Path) -> None:
    assert read_retrieval_judgments(tmp_path / "missing") == ({}, None)
    assert load_retrieval_judgments(tmp_path / "missing") == {}
    with pytest.raises(IsADirectoryError):
        read_retrieval_judgments(tmp_path)
    path = tmp_path / "invalid.csv"
    path.write_bytes(b"\xff")
    with pytest.raises(ValueError, match="Invalid retrieval judgments"):
        read_retrieval_judgments(path)


def config(tmp_path: Path) -> systems.ExperimentConfig:
    return systems.ExperimentConfig(
        methods=["full"],
        dimensions=[],
        include_tfidf=True,
        include_pagerank=True,
        latency_repeats=1,
        artifacts_dir=str(tmp_path / "artifacts"),
    )


@pytest.mark.parametrize("row", ["q,999999,1", "q,999999,0\nq,1,1", "q,1,nan"])
def test_bad_labels_fail_before_encoder_and_leave_failed_run(
    populated_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str
) -> None:
    monkeypatch.setattr(labels, "LABELS_DIR", tmp_path)
    write_labels(tmp_path / "retrieval_judgments.csv", "query,article_id,relevance\n" + row + "\n")

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid judgments must fail before encoder initialization")

    monkeypatch.setattr(systems, "get_embedder", forbidden)
    run = systems.run_experiment(populated_session, config(tmp_path))
    assert run.status == "failed"
    assert run.errors and ("judgments" in run.errors["error"])
    assert not list((tmp_path / "artifacts").rglob("metrics.json"))


@pytest.mark.parametrize("kind", ["unmatched", "self_only", "zero_only_selected"])
def test_no_usable_reviewed_queries_never_falls_back(
    populated_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    articles = list(populated_session.scalars(select(Article).order_by(Article.id)))
    source, other = articles[0].id, articles[1].id
    row = {
        "unmatched": f"other query,{other},1\n",
        "self_only": f"selected,{source},1\n",
        "zero_only_selected": f"selected,{other},0\nother query,{other},1\n",
    }[kind]
    monkeypatch.setattr(labels, "LABELS_DIR", tmp_path)
    monkeypatch.setattr(systems, "build_queries", lambda *a, **kw: [("selected", source)])
    write_labels(tmp_path / "retrieval_judgments.csv", "query,article_id,relevance\n" + row)
    run = systems.run_experiment(populated_session, config(tmp_path))
    assert run.status == "failed"
    assert "no generated queries" in run.errors["error"]
    assert not list((tmp_path / "artifacts").rglob("metrics.json"))


def test_real_sweep_audits_selection_self_exclusion_and_unretrievable_positives(
    populated_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from newstrace.ingestion.base import RawArticle
    from newstrace.ingestion.pipeline import persist_articles

    session = populated_session
    existing = list(session.scalars(select(Article).order_by(Article.id)))
    source, other = existing[0].id, existing[1].id
    persist_articles(
        session,
        [
            RawArticle(
                url="https://unembedded.example/report",
                title="Unembedded candidate report",
                source_domain="unembedded.example",
                source_adapter="test",
            )
        ],
    )
    missing_vector = session.scalar(
        select(Article.id).where(Article.source_domain == "unembedded.example")
    )
    monkeypatch.setattr(labels, "LABELS_DIR", tmp_path)
    monkeypatch.setattr(
        systems,
        "build_queries",
        lambda *a, **kw: [
            ("atlas", source),
            ("atlas", source),
            ("no label", other),
        ],
    )
    monkeypatch.setattr(report, "make_plots", lambda *a, **kw: [])
    path = write_labels(
        tmp_path / "retrieval_judgments.csv",
        "query,article_id,relevance\n"
        + f"atlas,{source},2\natlas,{other},0.5\natlas,{missing_vector},1\n"
        + f"unused,{other},1\nzero query,{other},0\n",
    )
    run = systems.run_experiment(session, config(tmp_path))
    assert run.status == "completed", run.errors
    metrics = json.loads((Path(run.artifact_path) / "metrics.json").read_text())
    assert metrics["judgment_source"] == "human_reviewed"
    assert metrics["query_count"] == 1
    audit = metrics["judgment_input_audit"]
    assert audit == {
        "schema_version": 1,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": 5,
        "queries": 3,
        "positive_rows": 4,
        "zero_relevance_rows": 1,
        "relevance_policy": "binary: relevance > 0; zero is nonrelevant",
        "generated_queries": 3,
        "unique_generated_queries": 2,
        "evaluated_queries": 1,
        "unevaluated_reviewer_queries": 2,
        "removed_source_positives": 1,
        "evaluated_positive_pairs": 2,
        "positive_pairs_outside_pool": 1,
    }
    # Every search variant has the same two-positive denominator; the source is excluded.
    assert metrics["results"][0]["retrieval_recall_at_10"] == 0.5
    assert metrics["tfidf_baseline"]["retrieval"]["recall_at_10"] == 0.5
    text = (Path(run.artifact_path) / "report.md").read_text()
    assert audit["sha256"] in text
    assert "Grades are binarized" in text
    assert "1 evaluated positive pairs are outside" in text


def test_historical_report_does_not_invent_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(report, "make_plots", lambda *a, **kw: [])
    text = report.write_report(tmp_path, {}).read_text()
    assert "Reviewer input audit: unavailable" in text


@pytest.mark.parametrize("valid", [True, False])
def test_experiment_cli_reports_reviewed_run_or_input_failure(
    populated_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    valid: bool,
) -> None:
    import runpy

    from newstrace.models import EvaluationRun

    session = populated_session
    articles = list(session.scalars(select(Article).order_by(Article.id)))
    split = systems.chronological_split(articles)
    queries = systems.build_queries([a for a in articles if a.id in split.test_ids], limit=1)
    assert queries
    query, source = queries[0]
    other = next(a.id for a in articles if a.id != source)
    monkeypatch.setattr(labels, "LABELS_DIR", tmp_path)
    monkeypatch.setattr(report, "make_plots", lambda *a, **kw: [])
    write_labels(
        tmp_path / "retrieval_judgments.csv",
        "query,article_id,relevance\n" + f"{query},{other if valid else 999999},1\n",
    )
    session.commit()
    main = runpy.run_path(str(Path(__file__).parents[2] / "scripts/run_experiments.py"))["main"]
    assert main(["--methods", "full", "--no-pagerank", "--no-tfidf", "--max-queries", "1"]) == (
        0 if valid else 1
    )
    session.expire_all()
    run = session.scalar(select(EvaluationRun))
    assert run is not None
    output = capsys.readouterr().out
    if valid:
        assert "Reviewer judgments: 1 evaluated queries" in output
        assert run.status == "completed"
        assert run.metrics["query_count"] == 1
        assert run.metrics["judgment_input_audit"]["evaluated_queries"] == 1
        assert run.metrics["judgment_source"] == "human_reviewed"
    else:
        assert run.status == "failed"
        assert "missing article IDs" in output
        assert not (Path(run.artifact_path) / "metrics.json").exists()
