"""Fail closed on ambiguous BEIR populations; synthetic data, no quality claims."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from newstrace.evaluation import beir


def write_dataset(root: Path) -> Path:
    directory = root / "mini"
    (directory / "qrels").mkdir(parents=True)
    (directory / "corpus.jsonl").write_text(
        "".join(
            json.dumps({"_id": f"d{i}", "title": f"Report {i}", "text": "Evidence"}) + "\n"
            for i in range(1, 5)
        ),
        encoding="utf-8",
    )
    (directory / "queries.jsonl").write_text(
        "".join(
            json.dumps({"_id": qid, "text": "Report evidence"}) + "\n"
            for qid in ("q1", "q2", "unjudged")
        ),
        encoding="utf-8",
    )
    (directory / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td4\t2\nq2\td3\t1\n",
        encoding="utf-8",
    )
    return directory


def config(root: Path, **kwargs: object) -> beir.BeirConfig:
    return beir.BeirConfig(dataset="mini", data_dir=str(root), methods=["full"], **kwargs)


def forbid_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("invalid input must fail before encoder initialization")

    monkeypatch.setattr(beir, "get_embedder", forbidden)


@pytest.mark.parametrize("missing", ["document", "query"])
@pytest.mark.parametrize("limited", [False, True])
def test_missing_positive_references_fail_before_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing: str, limited: bool
) -> None:
    directory = write_dataset(tmp_path)
    path = directory / ("corpus.jsonl" if missing == "document" else "queries.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    # Outside the selected prefix as well: limits must not conceal broken inputs.
    path.write_text("\n".join(lines[:2] if missing == "document" else lines[:1]) + "\n")
    forbid_embedder(monkeypatch)
    with pytest.raises(ValueError, match=rf"missing.*{missing}"):
        beir.run_beir(
            config(
                tmp_path, max_documents=1 if limited else None, max_queries=1 if limited else None
            )
        )


def test_duplicate_corpus_ids_fail_even_outside_budget(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "corpus.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": "d4", "text": "Ambiguous evidence"}) + "\n")
    with pytest.raises(ValueError, match=r"corpus.jsonl.*duplicate.*document ID"):
        beir.load_dataset(config(tmp_path, max_documents=1))


@pytest.mark.parametrize("score", ["bad", "NaN", "inf", "-inf"])
def test_invalid_qrel_scores_are_not_silently_ignored(tmp_path: Path, score: str) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "qrels" / "test.tsv").open("a", encoding="utf-8") as handle:
        handle.write(f"q2\td2\t{score}\n")
    with pytest.raises(ValueError, match=r"test.tsv.*score"):
        beir.load_dataset(config(tmp_path))


def test_duplicate_qrel_pairs_are_rejected(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "qrels" / "test.tsv").open("a", encoding="utf-8") as handle:
        handle.write("q1\td1\t0\n")
    with pytest.raises(ValueError, match=r"test.tsv.*duplicate.*pair"):
        beir.load_dataset(config(tmp_path))


@pytest.mark.parametrize(
    "row", ["q1\td1", "q1\td1\t1\textra", "\td1\t1", "q1\t \t1", '"unterminated']
)
def test_malformed_qrels_have_line_context(tmp_path: Path, row: str) -> None:
    directory = write_dataset(tmp_path)
    (directory / "qrels" / "test.tsv").write_text(row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"test.tsv line 1:"):
        beir.load_dataset(config(tmp_path))


@pytest.mark.parametrize("filename", ["corpus.jsonl", "queries.jsonl"])
@pytest.mark.parametrize(
    "record",
    [None, [], 3, {}, {"_id": True}, {"_id": 1}, {"_id": "  "}, {"_id": "other", "text": []}],
)
def test_invalid_jsonl_records_fail_even_beyond_limits(
    tmp_path: Path, filename: str, record: object
) -> None:
    directory = write_dataset(tmp_path)
    with (directory / filename).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match=rf"{filename} line \d+:"):
        beir.load_dataset(config(tmp_path, max_documents=1, max_queries=1))


@pytest.mark.parametrize("filename", ["corpus.jsonl", "queries.jsonl", "qrels/test.tsv"])
@pytest.mark.parametrize("raw", [b"\xff\n", b"{broken\n"])
def test_invalid_encoding_and_syntax_have_file_context(
    tmp_path: Path, filename: str, raw: bytes
) -> None:
    directory = write_dataset(tmp_path)
    (directory / filename).write_bytes(raw)
    with pytest.raises(ValueError, match=rf"{filename} line 1:"):
        beir.load_dataset(config(tmp_path))


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
@pytest.mark.parametrize("name", ["max_documents", "max_queries", "top_k"])
def test_invalid_limits_rejected_without_loading(tmp_path: Path, name: str, value: object) -> None:
    with pytest.raises(ValueError, match=name):
        config(tmp_path, **{name: value})


@pytest.mark.parametrize("value", [0, -0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_fit_fraction_rejected(tmp_path: Path, value: float) -> None:
    with pytest.raises(ValueError, match="fit_fraction"):
        config(tmp_path, fit_fraction=value)


def test_mutated_config_is_checked_again(tmp_path: Path) -> None:
    selected = config(tmp_path)
    selected.max_queries = -1
    with pytest.raises(ValueError, match="max_queries"):
        beir.load_dataset(selected)


def test_duplicate_unjudged_query_is_also_ambiguous(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "queries.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": "unjudged", "text": "different"}) + "\n")
    with pytest.raises(ValueError, match=r"queries.jsonl.*duplicate query ID"):
        beir.load_dataset(config(tmp_path, max_queries=1))


@pytest.mark.parametrize("content", ["", "query-id\tcorpus-id\tscore\n", "q1\td1\t0\nq2\td2\t-1\n"])
def test_no_positive_judgments_fail_before_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    directory = write_dataset(tmp_path)
    (directory / "qrels" / "test.tsv").write_text(content, encoding="utf-8")
    forbid_embedder(monkeypatch)
    with pytest.raises(ValueError, match="no positive relevance"):
        beir.run_beir(config(tmp_path))


def test_fractional_positive_scores_and_nonpositive_audit(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    # Nonpositive qrels do not require a retrievable document or query.
    (directory / "qrels" / "test.tsv").write_text(
        "\nquery_id\tcorpus_id\tscore\nq1\td1\t0.5\nq1\td4\t2.0\n"
        "q2\td3\t1\nabsent\tabsent\t0\nq1\tnegative\t-1\n\n",
        encoding="utf-8",
    )
    metrics = beir.run_beir(config(tmp_path, include_tfidf=False))
    audit = metrics["dataset"]["input_audit"]
    assert (audit["qrel_rows"], audit["positive_qrels"], audit["nonpositive_qrels"]) == (5, 3, 2)
    assert audit["unjudged_queries"] == 1
    rows = {row["query_id"]: row for row in metrics["per_query"]}
    assert rows["q1"]["relevant_document_ids"] == ["d1", "d4"]
    assert rows["q1"]["relevant_count"] == 2
    assert rows["q2"]["relevant_count"] == 1


@pytest.mark.parametrize("limits", [False, True])
def test_counts_and_exact_input_fingerprints_survive_reporting(
    tmp_path: Path, limits: bool
) -> None:
    directory = write_dataset(tmp_path)
    metrics = beir.run_beir(
        config(tmp_path, max_documents=1 if limits else None, max_queries=1 if limits else None)
    )
    audit = metrics["dataset"]["input_audit"]
    assert audit == {
        "schema_version": 1,
        "file_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
        },
        "corpus_documents": 4,
        "query_records": 3,
        "positive_queries": 2,
        "unjudged_queries": 1,
        "qrel_rows": 3,
        "positive_qrels": 3,
        "nonpositive_qrels": 0,
        "selected_documents": 2 if limits else 4,
        "selected_queries": 1 if limits else 2,
        "selected_positive_qrels": 2 if limits else 3,
        "documents_truncated": limits,
        "queries_truncated": limits,
        "all_positive_references_resolved": True,
    }
    table = beir.render_table(metrics)
    assert ("Limited run" in table) == limits
    assert ("Full dataset selection" in table) != limits
    assert f"| Positive qrels | 3 | {2 if limits else 3} |" in table
    assert all(digest in table for digest in audit["file_sha256"].values())
    for row in metrics["per_query"]:
        assert len(row["relevant_document_ids"]) == row["relevant_count"]
    # Historical artifacts must not be presented as having passed this audit.
    del metrics["dataset"]["input_audit"]
    assert "Input audit unavailable" in beir.render_table(metrics)


def test_limits_at_or_above_population_are_not_claimed_truncated(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    dataset = beir.load_dataset(config(tmp_path, max_documents=4, max_queries=99))
    assert not dataset.input_audit["documents_truncated"]
    assert not dataset.input_audit["queries_truncated"]


def test_all_relevant_corpus_can_fill_beyond_budget_without_actual_truncation(
    tmp_path: Path,
) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "qrels" / "test.tsv").open("a", encoding="utf-8") as handle:
        handle.write("q1\td2\t1\n")
    dataset = beir.load_dataset(config(tmp_path, max_documents=1))
    assert dataset.doc_ids == ["d1", "d2", "d3", "d4"]
    assert not dataset.input_audit["documents_truncated"]


def test_fingerprints_use_one_full_read_with_original_line_endings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = write_dataset(tmp_path)
    names = ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
    expected = {}
    for name in names:
        path = directory / name
        data = b"\r\n" + path.read_bytes().replace(b"\n", b"\r\n") + b"\r\n"
        path.write_bytes(data)
        expected[name] = hashlib.sha256(data).hexdigest()
    original_open = Path.open
    opened = []

    def recording_open(path, mode="r", *args, **kwargs):
        opened.append((path.relative_to(directory).as_posix(), mode))
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", recording_open)
    dataset = beir.load_dataset(config(tmp_path, max_documents=1, max_queries=1))
    assert sorted(opened) == [(name, "rb") for name in sorted(names)]
    assert dataset.input_audit["file_sha256"] == expected
    assert dataset.input_audit["qrel_rows"] == 3


def test_required_documents_can_exceed_budget_without_losing_judgments(tmp_path: Path) -> None:
    write_dataset(tmp_path)
    dataset = beir.load_dataset(config(tmp_path, max_documents=1))
    assert dataset.doc_ids == ["d1", "d3", "d4"]
    assert {doc for values in dataset.qrels.values() for doc in values} <= set(dataset.doc_ids)


def test_null_corpus_text_and_title_keep_existing_normalization(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "corpus.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": "empty", "title": None, "text": None}) + "\n")
    dataset = beir.load_dataset(config(tmp_path))
    assert dataset.documents[-1] == ""


def test_ids_preserve_distinct_whitespace_and_unicode(tmp_path: Path) -> None:
    directory = write_dataset(tmp_path)
    with (directory / "corpus.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": " d1 ", "text": "Different identity"}) + "\n")
    with (directory / "queries.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"_id": "研究/β", "text": "Distinct query"}) + "\n")
    with (directory / "qrels" / "test.tsv").open("a", encoding="utf-8") as handle:
        handle.write("研究/β\t d1 \t1\n")
    dataset = beir.load_dataset(config(tmp_path))
    assert dataset.doc_ids[-1] == " d1 "
    assert dataset.qrels["研究/β"] == {" d1 ": 1.0}


@pytest.mark.parametrize("failure", ["missing", "malformed", "limits", "encoding"])
def test_cli_input_errors_are_readable_and_create_no_artifacts(
    tmp_path: Path, failure: str
) -> None:
    directory = write_dataset(tmp_path)
    extra = []
    if failure == "missing":
        (directory / "corpus.jsonl").unlink()
    elif failure == "malformed":
        (directory / "qrels" / "test.tsv").write_text("[red]\td1\tNaN\n")
    elif failure == "encoding":
        (directory / "queries.jsonl").write_bytes(b"\xff\n")
    else:
        extra = ["--max-queries", "-1", "--download"]
    artifacts = tmp_path / "exported"
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_beir.py",
            "--dataset",
            "mini",
            "--data-dir",
            str(tmp_path),
            "--artifacts-dir",
            str(artifacts),
            *extra,
        ],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "BEIR input error:" in completed.stdout
    assert "Traceback" not in completed.stdout + completed.stderr
    assert "Downloading" not in completed.stdout
    assert not artifacts.exists()
