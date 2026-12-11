"""Offline dataset integrity and artifact contracts, without quality claims."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from newstrace.evaluation import cluster_bench as bench


def record(doc_id: object = "a", **changes: object) -> dict:
    return {
        "id": doc_id,
        "cluster": "story",
        "title": "A report",
        "text": "Details",
        "date": "2015-03-01 08:00:00",
        "source": "example",
        "lang": "eng",
        **changes,
    }


def write(root: Path, split: str, records: object) -> Path:
    path = root / f"dataset.{split}.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def config(root: Path, **kwargs: object) -> bench.ClusterBenchConfig:
    return bench.ClusterBenchConfig(
        data_dir=str(root), learn_weights=False, thresholds=[0.62], **kwargs
    )


def forbid_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("invalid data must fail before encoder initialization")

    monkeypatch.setattr(bench, "get_embedder", forbidden)


def test_duplicate_ids_rejected_before_prefix(tmp_path: Path) -> None:
    write(tmp_path, "test", [record("a"), record("b"), record("b")])
    with pytest.raises(ValueError, match=r"duplicate.*ID"):
        bench.load_split(config(tmp_path, max_documents=1), "test")


def test_dev_test_overlap_rejected_before_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "test", [record("shared")])
    write(tmp_path, "dev", [record("shared")])
    forbid_embedder(monkeypatch)
    with pytest.raises(ValueError, match="overlap"):
        bench.run_cluster_bench(config(tmp_path))


def test_prefix_artifacts_do_not_claim_published_comparability(tmp_path: Path) -> None:
    path = write(tmp_path, "test", [record("a"), record("b")])
    metrics = bench.run_cluster_bench(config(tmp_path, tune=False, max_documents=1))
    audit = metrics["dataset"]["input_audit"]["test"]
    assert audit["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (audit["language_documents"], audit["selected_documents"], audit["truncated"]) == (
        2,
        1,
        True,
    )
    assert metrics["published"] == []
    assert "directly comparable" not in " ".join(metrics["notes"])
    assert "prefix" in bench.render_table(metrics).lower()


@pytest.mark.parametrize("value", [None, True, False, 1.5, [], {}, "", "  "])
@pytest.mark.parametrize("field", ["id", "cluster"])
def test_invalid_identifiers_have_record_context(tmp_path: Path, field: str, value: object) -> None:
    write(tmp_path, "test", [record(**{field: value})])
    with pytest.raises(
        ValueError, match=rf"dataset.test.json record 1.*{field if field == 'cluster' else 'ID'}"
    ):
        bench.load_split(config(tmp_path), "test")


@pytest.mark.parametrize("records", [{}, None, [None], [3], ["record"]])
def test_invalid_containers_rejected(tmp_path: Path, records: object) -> None:
    write(tmp_path, "test", records)
    with pytest.raises(ValueError, match=r"dataset.test.json"):
        bench.load_split(config(tmp_path), "test")


@pytest.mark.parametrize("raw", [b"[", b"\xff"])
def test_bad_json_has_filename(tmp_path: Path, raw: bytes) -> None:
    (tmp_path / "dataset.test.json").write_bytes(raw)
    with pytest.raises(ValueError, match=r"dataset.test.json: invalid JSON"):
        bench.load_split(config(tmp_path), "test")


@pytest.mark.parametrize(
    "field,value",
    [
        ("date", None),
        ("date", "bad"),
        ("date", 15),
        ("date", "2015-02-30 00:00:00"),
        ("title", 3),
        ("text", []),
        ("source", {}),
    ],
)
def test_malformed_consumed_fields_rejected(tmp_path: Path, field: str, value: object) -> None:
    write(tmp_path, "test", [record(**{field: value})])
    with pytest.raises(ValueError, match=rf"record 1.*{field}"):
        bench.load_split(config(tmp_path), "test")


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_limit_precedes_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: object
) -> None:
    forbid_embedder(monkeypatch)
    with pytest.raises(ValueError, match="max_documents"):
        bench.run_cluster_bench(config(tmp_path, max_documents=limit))


def test_ids_canonicalized_before_duplicate_check(tmp_path: Path) -> None:
    write(tmp_path, "test", [record(1), record("1")])
    with pytest.raises(ValueError, match="duplicate"):
        bench.load_split(config(tmp_path), "test")


def test_integer_labels_null_text_and_other_languages_preserve_contract(tmp_path: Path) -> None:
    write(
        tmp_path,
        "test",
        [record(2, cluster=4, title=None, text=None, source="  "), record(None, lang="deu")],
    )
    (document,) = bench.load_split(config(tmp_path), "test")
    assert (document.doc_id, document.cluster, document.title, document.text, document.source) == (
        "2",
        "4",
        "",
        "",
        "unknown",
    )


def test_full_split_checked_beyond_prefix(tmp_path: Path) -> None:
    write(tmp_path, "test", [record("a"), record("b", cluster=None)])
    with pytest.raises(ValueError, match=r"record 2.*cluster"):
        bench.load_split(config(tmp_path, max_documents=1), "test")


def test_overlap_outside_both_prefixes_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "test", [record("a"), record("shared", date="2015-03-02 08:00:00")])
    write(tmp_path, "dev", [record("b"), record("shared", date="2015-03-02 08:00:00")])
    forbid_embedder(monkeypatch)
    with pytest.raises(ValueError, match="1 shared IDs"):
        bench.run_cluster_bench(config(tmp_path, max_documents=1))


@pytest.mark.parametrize("failure", ["empty", "missing", "malformed", "duplicate"])
def test_dev_failures_precede_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    write(tmp_path, "test", [record("test")])
    if failure == "empty":
        write(tmp_path, "dev", [record("dev", lang="deu")])
    elif failure == "malformed":
        write(tmp_path, "dev", [record("dev", date="bad")])
    elif failure == "duplicate":
        write(tmp_path, "dev", [record("dev"), record("dev")])
    forbid_embedder(monkeypatch)
    with pytest.raises((ValueError, FileNotFoundError)):
        bench.run_cluster_bench(config(tmp_path))


def test_no_tuning_does_not_open_dev(tmp_path: Path) -> None:
    write(tmp_path, "test", [record("shared")])
    (tmp_path / "dataset.dev.json").write_text("invalid", encoding="utf-8")
    metrics = bench.run_cluster_bench(config(tmp_path, tune=False))
    assert metrics["dataset"]["input_audit"]["dev"] is None
    assert metrics["dataset"]["split_id_check"] == "not_checked_no_tuning"
    assert metrics["published"] == bench.PUBLISHED_EN
    table = bench.render_table(metrics)
    assert "reference context" in table
    assert "not_checked_no_tuning" in table


def test_fingerprint_tracks_bytes_but_stream_tracks_normalized_order(tmp_path: Path) -> None:
    records = [record("b"), record("a")]
    path = write(tmp_path, "test", records)
    initial = bench.run_cluster_bench(config(tmp_path, tune=False))["dataset"]["input_audit"][
        "test"
    ]
    path.write_text(json.dumps(list(reversed(records)), indent=4), encoding="utf-8")
    reordered = bench.run_cluster_bench(config(tmp_path, tune=False))["dataset"]["input_audit"][
        "test"
    ]
    assert initial["file_sha256"] != reordered["file_sha256"]
    assert initial["selected_stream_sha256"] == reordered["selected_stream_sha256"]
    assert initial["stream_fingerprint_version"] == 1
    assert initial["records"] == 2
    canonical = [
        {
            "doc_id": doc_id,
            "cluster": "story",
            "title": "A report",
            "text": "Details",
            "published_at": "2015-03-01T08:00:00+00:00",
            "source": "example",
        }
        for doc_id in ("a", "b")
    ]
    expected = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    assert initial["selected_stream_sha256"] == expected


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "c"),
        ("cluster", "other"),
        ("title", "Changed"),
        ("text", "Other details"),
        ("date", "2015-03-02 08:00:00"),
        ("source", "other"),
    ],
)
def test_stream_fingerprint_includes_every_consumed_field(
    tmp_path: Path, field: str, value: object
) -> None:
    write(tmp_path, "test", [record()])
    initial = bench.run_cluster_bench(config(tmp_path, tune=False))["dataset"]["input_audit"][
        "test"
    ]
    write(tmp_path, "test", [record(**{field: value})])
    changed = bench.run_cluster_bench(config(tmp_path, tune=False))["dataset"]["input_audit"][
        "test"
    ]
    assert initial["selected_stream_sha256"] != changed["selected_stream_sha256"]


def test_fingerprint_uses_same_read_as_scored_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write(tmp_path, "test", [record()])
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    actual_embedder = bench.get_embedder

    def replace_file(settings):
        path.write_text("corrupted after loading", encoding="utf-8")
        return actual_embedder(settings)

    monkeypatch.setattr(bench, "get_embedder", replace_file)
    metrics = bench.run_cluster_bench(config(tmp_path, tune=False))
    assert metrics["dataset"]["input_audit"]["test"]["file_sha256"] == expected
    assert metrics["results"][0]["items"] == 1


def test_dev_only_truncation_omits_published_rows(tmp_path: Path) -> None:
    write(tmp_path, "test", [record("test")])
    write(tmp_path, "dev", [record("dev1"), record("dev2")])
    metrics = bench.run_cluster_bench(config(tmp_path, max_documents=1))
    assert not metrics["dataset"]["input_audit"]["test"]["truncated"]
    assert metrics["dataset"]["input_audit"]["dev"]["truncated"]
    assert metrics["dataset"]["split_id_check"] == "disjoint"
    assert not metrics["published"]


def test_limit_above_population_is_full_stream(tmp_path: Path) -> None:
    write(tmp_path, "test", [record()])
    metrics = bench.run_cluster_bench(config(tmp_path, tune=False, max_documents=10))
    assert not metrics["dataset"]["input_audit"]["test"]["truncated"]
    assert metrics["published"]


def test_cli_writes_audited_json_and_markdown_and_rejects_leakage(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    write(tmp_path, "test", [record("a"), record("b")])
    write(tmp_path, "dev", [record("a")])
    artifacts = tmp_path / "out"
    command = [
        sys.executable,
        str(root / "scripts/run_cluster_bench.py"),
        "--data-dir",
        str(tmp_path),
        "--artifacts-dir",
        str(artifacts),
        "--no-learn",
        "--thresholds",
        "0.62",
    ]
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "NEWSTRACE_EMBEDDING_BACKEND": "hashing"}
    rejected = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert rejected.returncode == 1
    assert "overlap" in rejected.stdout
    assert "Traceback" not in rejected.stderr
    assert not artifacts.exists()
    accepted = subprocess.run(
        [*command, "--no-tune", "--max-documents", "1"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert accepted.returncode == 0, accepted.stderr
    (saved,) = artifacts.rglob("metrics.json")
    metrics = json.loads(saved.read_text())
    table = saved.with_name("results.md").read_text()
    audit = metrics["dataset"]["input_audit"]["test"]
    assert audit["file_sha256"] in table
    assert audit["selected_stream_sha256"] in table
    assert "Prefix run" in table
    assert "Miranda et al.: + timestamps" not in table
    assert not metrics["published"]


def test_legacy_metrics_still_render_without_audit() -> None:
    assert "Story clustering" in bench.render_table({})
