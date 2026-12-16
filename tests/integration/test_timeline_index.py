"""The indexed rule preserves real API and summary outputs and live updates."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from scripts.benchmark_timeline import benchmark, linear_timeline, synthetic_story
from sqlalchemy.orm import Session
from typer.testing import CliRunner

from newstrace import stories
from newstrace.api.routes import summaries
from newstrace.cli import app
from newstrace.models import Article, ClusterMembership, StoryCluster
from newstrace.stories import load_story
from newstrace.summarization import extractive
from tests.conftest import BASE_TIME
from tests.unit.test_timeline_novelty import LinearOracle


def _persist_story(session: Session) -> tuple[int, int]:
    story = StoryCluster(display_title="Timeline index compatibility")
    session.add(story)
    session.flush()
    texts = [
        "Northwind announced a new model today. A b c d. A b c e. A b e f.",
        "A copied sentence cannot suppress later information.",
        "Northwind announced a new model today. A copied sentence cannot suppress later information.",
        "Undated reports have separate publication uncertainty.",
    ]
    articles = []
    for i, text in enumerate(texts):
        url = f"https://timeline{i}.example/report"
        article = Article(
            url=url,
            canonical_url=url,
            title="",
            description=text,
            source_domain=f"timeline{i}.example",
            normalized_text_hash=f"timeline-text-{i}",
            normalized_title_hash=f"timeline-title-{i}",
            published_at=BASE_TIME if i < 3 else None,
            is_near_duplicate=i == 1,
            duplicate_of_article_id=articles[0].id if i == 1 else None,
        )
        session.add(article)
        session.flush()
        session.add(
            ClusterMembership(story_cluster_id=story.id, article_id=article.id, similarity=0.8)
        )
        articles.append(article)
    session.commit()
    return story.id, articles[0].id


@pytest.mark.parametrize("include_duplicates", [False, True])
def test_timeline_and_summary_api_match_linear_outputs(
    api_client: TestClient,
    populated_session: Session,
    monkeypatch: pytest.MonkeyPatch,
    include_duplicates: bool,
) -> None:
    story_id, _ = _persist_story(populated_session)
    monkeypatch.setattr(summaries, "utcnow", lambda: BASE_TIME)
    url = f"/stories/{story_id}/timeline?include_duplicates={str(include_duplicates).lower()}"
    actual = api_client.get(url)
    summary = api_client.post(f"/summaries/story/{story_id}", json={"method": "extractive"})
    assert actual.status_code == summary.status_code == 200
    assert any(entry["new_sentences"] for entry in actual.json()["entries"])
    assert summary.json()["summary"]["statements"]
    monkeypatch.setattr(stories, "SentenceNoveltyIndex", LinearOracle)
    assert api_client.get(url).json() == actual.json()
    assert (
        api_client.post(f"/summaries/story/{story_id}", json={"method": "extractive"}).json()
        == summary.json()
    )


def test_story_cli_and_summary_citations_match_frozen_baseline(
    populated_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    story_id, _ = _persist_story(populated_session)
    bundle = load_story(populated_session, story_id)
    assert bundle is not None
    actual = extractive.ExtractiveSummarizer(populated_session).summarize_bundle(bundle)
    cli = CliRunner().invoke(app, ["story", str(story_id)])
    assert cli.exit_code == 0, cli.output
    assert "Grounded summary" in cli.output
    monkeypatch.setattr(extractive, "build_timeline", linear_timeline)
    expected = extractive.ExtractiveSummarizer(populated_session).summarize_bundle(bundle)
    assert actual == expected
    assert actual.citation_coverage() == 1
    monkeypatch.setattr(stories, "build_timeline", linear_timeline)
    old_cli = CliRunner().invoke(app, ["story", str(story_id)])
    assert old_cli.exit_code == 0
    assert old_cli.output == cli.output


def test_live_text_edits_rebuild_request_local_index(
    api_client: TestClient, populated_session: Session
) -> None:
    story_id, article_id = _persist_story(populated_session)
    before = api_client.get(f"/stories/{story_id}/timeline").json()
    article = populated_session.get(Article, article_id)
    assert article is not None
    article.description = "Updated material contains entirely different scientific evidence."
    populated_session.commit()
    after = api_client.get(f"/stories/{story_id}/timeline").json()
    assert after != before
    assert after["entries"][0]["new_sentences"] == [article.description]
    later_report = next(e for e in after["entries"] if e["article"]["id"] == article_id + 2)
    assert "Northwind announced a new model today." in later_report["new_sentences"]


@pytest.mark.parametrize("workload", ["sparse", "common_heavy", "repeated"])
def test_benchmark_reference_matches_timeline(workload: str) -> None:
    bundle = synthetic_story(workload, 8, 549)
    assert stories.build_timeline(bundle) == linear_timeline(bundle)
    assert len(bundle.articles) == 8


def test_benchmark_reports_real_measurements_and_stable_fingerprints() -> None:
    first = benchmark(reports=3, repeats=2, seed=549)
    second = benchmark(reports=3, repeats=1, seed=549)
    assert first["kind"] == "synthetic_timeline_microbenchmark"
    assert "not news quality" in first["note"]
    for one, two in zip(first["results"], second["results"], strict=True):
        assert one["equivalent"]
        assert one["input_sha256"] == two["input_sha256"]
        assert one["output_sha256"] == two["output_sha256"]
        assert one["sentences"] == 12
        for name in ("linear", "indexed"):
            assert len(one[name]["seconds"]) == 2
            assert all(sample > 0 for sample in one[name]["seconds"])
            assert one[name]["peak_traced_python_bytes"] > 0


@pytest.mark.parametrize("option", ["--reports", "--repeats"])
def test_benchmark_cli_rejects_nonpositive_counts(option: str) -> None:
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [sys.executable, str(root / "scripts/benchmark_timeline.py"), option, "0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 2
    assert "must be positive" in run.stderr
    assert not run.stdout


def test_benchmark_cli_emits_json() -> None:
    root = Path(__file__).resolve().parents[2]
    run = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/benchmark_timeline.py"),
            "--reports",
            "2",
            "--repeats",
            "1",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(json.loads(run.stdout)["results"]) == 3
