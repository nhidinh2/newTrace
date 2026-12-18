"""Independent count oracles and real benchmark/CLI text leakage contracts."""

from __future__ import annotations

import itertools
import json
import runpy
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from newstrace.evaluation import cluster_bench as bench
from newstrace.evaluation.text_overlap import audit_text_overlap, render_text_overlap

ROOT = Path(__file__).resolve().parents[2]


def document(doc_id: str, text: str = "Body", *, title: str = "Headline", label: str = "one"):
    return bench.BenchDocument(
        doc_id, title, text, datetime(2020, 1, 1, tzinfo=UTC), "source", label
    )


def write_split(root: Path, split: str, documents: list[bench.BenchDocument]) -> None:
    rows = [
        {
            "id": d.doc_id,
            "title": d.title,
            "text": d.text,
            "cluster": d.cluster,
            "date": "2020-01-01 00:00:00",
            "source": d.source,
            "lang": "eng",
        }
        for d in documents
    ]
    (root / f"dataset.{split}.json").write_text(json.dumps(rows), encoding="utf-8")


def test_different_ids_and_labels_do_not_hide_cross_split_overlap() -> None:
    dev = [document("d1"), document("d2"), document("other", "Other")]
    test = [document("t1", label="unrelated"), document("t2"), document("t3")]
    audit = audit_text_overlap(test, dev)
    cross = audit["cross_split"]
    assert (
        cross["status"],
        cross["groups"],
        cross["dev_documents"],
        cross["test_documents"],
        cross["pairs"],
    ) == ("overlap", 1, 2, 3, 6)
    assert audit["dev"]["duplicate_pairs"] == 1
    assert audit["test"]["label_conflict_pairs"] == 2
    assert "Body" not in json.dumps(audit)
    assert "different-label pairs" in render_text_overlap(audit)


@pytest.mark.parametrize(
    "title,text",
    [
        ("Headline", "  Body\n\t"),
        ("\uff28\uff45\uff41\uff44\uff4c\uff49\uff4e\uff45", "\uff22\uff4f\uff44\uff59"),
        ("Headline\x00", "Body"),
        ("Headline.", "Body"),
    ],
)
def test_normalization_uses_production_body_assembly(title: str, text: str) -> None:
    audit = audit_text_overlap([document("test", text, title=title)], [document("dev")])
    assert audit["cross_split"]["pairs"] == 1


@pytest.mark.parametrize(
    "title,text",
    [
        ("headline", "Body"),
        ("Headline", "body"),
        ("Headline!", "Body"),
        ("Headline", "Bódy"),
        ("Headline", "Body extra"),
        ("Headline", "Body 1.5"),
        ("Headline", "Body 15"),
        ("Headline", "Body no"),
        ("Headline", "Body?"),
    ],
)
def test_case_punctuation_numbers_and_different_content_remain_distinct(
    title: str, text: str
) -> None:
    audit = audit_text_overlap([document("test", text, title=title)], [document("dev")])
    assert audit["cross_split"]["status"] == "disjoint"


def test_blanks_are_counted_and_excluded_but_title_only_is_real_text() -> None:
    blank = document("blank", " \t", title="\n")
    titled = document("titled", "")
    audit = audit_text_overlap([blank, titled], [replace(blank, doc_id="dev"), titled])
    assert audit["test"]["blank_documents"] == 1
    assert audit["test"]["documents"] == 2
    assert audit["cross_split"]["test_documents"] == 1
    assert audit["cross_split"]["pairs"] == 1


def test_not_assessed_differs_from_empty_assessed_dev() -> None:
    assert audit_text_overlap([])["cross_split"]["status"] == "not_assessed"
    assert audit_text_overlap([], [])["cross_split"]["status"] == "disjoint"
    assert audit_text_overlap([])["dev"] is None


def test_conflict_counts_match_explicit_pair_oracle_and_are_order_invariant() -> None:
    documents = [
        document(str(i), text=text, label=label)
        for i, (text, label) in enumerate(
            [("A", "1"), ("A", "1"), ("A", "2"), ("A", "3"), ("B", "2"), ("B", "2"), ("C", "4")]
        )
    ]
    pairs = [(a, b) for a, b in itertools.combinations(documents, 2) if a.text == b.text]
    report = audit_text_overlap(documents, documents)
    assert report["test"]["duplicate_pairs"] == len(pairs) == 7
    assert (
        report["test"]["label_conflict_pairs"] == sum(a.cluster != b.cluster for a, b in pairs) == 5
    )
    assert report["test"]["label_conflict_groups"] == 1
    assert report == audit_text_overlap(documents[::-1], documents[::2] + documents[1::2])


def test_large_repeated_group_counts_pairs_without_emitting_pair_expansion() -> None:
    dev = [document(f"d{i:05}") for i in range(1000)]
    test = [document(f"t{i:05}") for i in range(1200)]
    report = audit_text_overlap(test, dev)
    assert report["cross_split"]["pairs"] == 1_200_000
    assert report["test"]["duplicate_pairs"] == 719_400
    assert report["cross_split"]["examples"][0]["test"]["omitted_documents"] == 1195
    assert len(json.dumps(report)) < 5000
    assert len(report["test"]["groups"][0]["sample"]) == 5


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_detail_limits_do_not_change_totals(limit: int) -> None:
    docs = [document(str(i), str(i // 2)) for i in range(12)]
    report = audit_text_overlap(docs, docs, max_groups=limit)
    assert report["test"]["duplicate_groups"] == 6
    assert report["test"]["omitted_groups"] == 6 - limit
    assert report["cross_split"]["omitted_groups"] == 6 - limit
    assert len(report["cross_split"]["examples"]) == limit
    assert report["cross_split"]["pairs"] == 24


@pytest.mark.parametrize("limit", [-1, 101, 1.5, True])
def test_invalid_detail_limit(limit) -> None:
    with pytest.raises(ValueError, match="max_groups"):
        audit_text_overlap([], [], max_groups=limit)


def test_strict_benchmark_stops_before_encoder_initialization(tmp_path: Path, monkeypatch) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("different-id")])
    monkeypatch.setattr(bench, "get_embedder", lambda *_: pytest.fail("encoder initialized"))
    with pytest.raises(ValueError, match="normalized text overlap"):
        bench.run_cluster_bench(
            bench.ClusterBenchConfig(data_dir=str(tmp_path), fail_on_text_overlap=True)
        )


def test_default_benchmark_retains_reports_and_exposes_audit(tmp_path: Path) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev")])
    metrics = bench.run_cluster_bench(
        bench.ClusterBenchConfig(
            data_dir=str(tmp_path),
            thresholds=[0.6],
            learn_weights=False,
        )
    )
    audit = metrics["dataset"]["text_overlap_audit"]
    assert audit["cross_split"]["status"] == "overlap"
    assert metrics["results"][0]["items"] == 1
    assert "Dev/test: overlap" in bench.render_table(metrics)


def test_no_tune_does_not_read_dev_or_claim_disjointness(tmp_path: Path) -> None:
    write_split(tmp_path, "test", [document("test")])
    metrics = bench.run_cluster_bench(bench.ClusterBenchConfig(data_dir=str(tmp_path), tune=False))
    assert metrics["dataset"]["text_overlap_audit"]["cross_split"]["status"] == "not_assessed"


def audit_cli():
    return runpy.run_path(str(ROOT / "scripts/audit_cluster_text.py"))["main"]


def test_real_audit_cli_writes_bounded_json_without_encoder(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev")])
    monkeypatch.setattr(bench, "get_embedder", lambda *_: pytest.fail("encoder initialized"))
    output = tmp_path / "out/audit.json"
    code = audit_cli()(
        [
            "--data-dir",
            str(tmp_path),
            "--output",
            str(output),
            "--fail-on-overlap",
            "--max-groups",
            "0",
        ]
    )
    assert code == 1
    report = json.loads(output.read_text())
    assert report["cross_split"]["groups"] == 1
    assert report["cross_split"]["examples"] == []
    assert report["selection"] == {"language": "eng", "max_documents": None}
    assert "Dev/test: overlap" in capsys.readouterr().out


def test_audit_cli_default_is_diagnostic_and_strict_clean_exits_zero(tmp_path: Path) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev")])
    assert audit_cli()(["--data-dir", str(tmp_path)]) == 0
    write_split(tmp_path, "dev", [document("dev", "Different")])
    assert audit_cli()(["--data-dir", str(tmp_path), "--fail-on-overlap"]) == 0


def test_cli_prefix_and_language_define_assessed_population(tmp_path: Path) -> None:
    write_split(tmp_path, "test", [document("1", "Unique"), document("2", "Shared")])
    write_split(tmp_path, "dev", [document("d", "Shared")])
    path = tmp_path / "dataset.dev.json"
    rows = json.loads(path.read_text())
    rows.append({**rows[0], "id": "foreign", "text": "Unique", "lang": "deu"})
    path.write_text(json.dumps(rows))
    output = tmp_path / "report.json"
    assert (
        audit_cli()(
            [
                "--data-dir",
                str(tmp_path),
                "--max-documents",
                "1",
                "--output",
                str(output),
                "--fail-on-overlap",
            ]
        )
        == 0
    )
    report = json.loads(output.read_text())
    assert report["test"]["documents"] == report["dev"]["documents"] == 1
    assert report["selection"]["max_documents"] == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["--max-documents", "0"],
        ["--max-documents", "-1"],
        ["--max-groups", "101"],
        ["--max-groups", "-1"],
    ],
)
def test_cli_invalid_options_fail_before_loading(arguments) -> None:
    with pytest.raises(SystemExit) as exc:
        audit_cli()(arguments)
    assert exc.value.code == 2


def test_cli_missing_data_and_empty_selected_language_are_explicit_errors(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        audit_cli()(["--data-dir", str(tmp_path)])
    assert exc.value.code == 2
    write_split(tmp_path, "dev", [])
    write_split(tmp_path, "test", [])
    with pytest.raises(SystemExit) as exc:
        audit_cli()(["--data-dir", str(tmp_path)])
    assert exc.value.code == 2


def test_benchmark_cli_strict_failure_does_not_write_metrics(tmp_path: Path, monkeypatch) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev")])
    monkeypatch.setattr(bench, "get_embedder", lambda *_: pytest.fail("encoder initialized"))
    main = runpy.run_path(str(ROOT / "scripts/run_cluster_bench.py"))["main"]
    output = tmp_path / "results"
    assert (
        main(
            ["--data-dir", str(tmp_path), "--artifacts-dir", str(output), "--fail-on-text-overlap"]
        )
        == 1
    )
    assert not output.exists()
    with pytest.raises(SystemExit) as exc:
        main(["--no-tune", "--fail-on-text-overlap"])
    assert exc.value.code == 2


def test_audit_digest_matches_the_production_embedding_text() -> None:
    from newstrace.utils import normalize_unicode, sha256_text

    doc = document("x", "Body. Second sentence", title="Title?")
    expected = sha256_text(normalize_unicode(bench._as_article(0, doc).body_text))
    audit = audit_text_overlap([doc], [doc])
    assert audit["cross_split"]["examples"][0]["sha256"] == expected


def test_same_label_name_across_splits_is_not_a_cross_split_label_judgment() -> None:
    same = audit_text_overlap([document("t", label="one")], [document("d", label="one")])
    different = audit_text_overlap([document("t", label="two")], [document("d", label="one")])
    assert same["cross_split"]["pairs"] == different["cross_split"]["pairs"] == 1
    assert same["test"]["label_conflict_pairs"] == different["test"]["label_conflict_pairs"] == 0


def test_direct_strict_no_tune_fails_without_loading_or_initializing(monkeypatch) -> None:
    monkeypatch.setattr(bench, "load_split", lambda *_: pytest.fail("data loaded"))
    monkeypatch.setattr(bench, "get_embedder", lambda *_: pytest.fail("encoder initialized"))
    with pytest.raises(ValueError, match="requires dev tuning"):
        bench.run_cluster_bench(bench.ClusterBenchConfig(tune=False, fail_on_text_overlap=True))


def test_audit_cli_does_not_create_databases_or_download(tmp_path: Path, monkeypatch) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev", "Different")])
    monkeypatch.setattr(bench, "create_engine", lambda *_: pytest.fail("database initialized"))
    monkeypatch.setattr(bench, "download", lambda *_: pytest.fail("data downloaded"))
    monkeypatch.setattr(bench, "get_embedder", lambda *_: pytest.fail("encoder initialized"))
    assert audit_cli()(["--data-dir", str(tmp_path)]) == 0


def test_audit_cli_unwritable_output_and_malformed_data_are_exit_two(tmp_path: Path) -> None:
    write_split(tmp_path, "test", [document("test")])
    write_split(tmp_path, "dev", [document("dev")])
    directory = tmp_path / "directory"
    directory.mkdir()
    with pytest.raises(SystemExit) as exc:
        audit_cli()(["--data-dir", str(tmp_path), "--output", str(directory)])
    assert exc.value.code == 2
    (tmp_path / "dataset.test.json").write_text("[invalid json")
    with pytest.raises(SystemExit) as exc:
        audit_cli()(["--data-dir", str(tmp_path)])
    assert exc.value.code == 2


def test_rendering_historical_metrics_remains_supported() -> None:
    assert "Text overlap audit" not in bench.render_table({"dataset": {}, "results": []})


def test_conflict_example_exposes_a_minority_label_outside_the_id_sample() -> None:
    docs = [document(f"a{i}") for i in range(12)] + [document("z", label="other")]
    report = audit_text_overlap(docs)
    group = report["test"]["groups"][0]
    assert {row["label"] for row in group["sample"]} == {"one"}
    assert {row["label"] for row in group["label_conflict_example"]} == {"one", "other"}
    assert group["label_conflict_pairs"] == 12


@pytest.mark.parametrize("bad_json", ["[null]", '["not a record"]', '[{"lang": "eng"}]', "null"])
def test_malformed_records_are_cli_input_errors(tmp_path: Path, bad_json: str) -> None:
    write_split(tmp_path, "dev", [document("dev")])
    (tmp_path / "dataset.test.json").write_text(bad_json)
    with pytest.raises(SystemExit) as exc:
        audit_cli()(["--data-dir", str(tmp_path)])
    assert exc.value.code == 2
