"""Summary API and real Story inspector share complete, read-only citation audits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

from newstrace.db import get_engine
from newstrace.models import StoryCluster
from newstrace.summarization.base import Evidence, StorySummary, SummarySection, SummaryStatement
from newstrace.summarization.extractive import ExtractiveSummarizer

ROOT = Path(__file__).resolve().parents[2]


def damaged_summary(story_id: int) -> StorySummary:
    return StorySummary(
        story_id=story_id,
        title="Inspection example",
        evidence=[
            Evidence(
                evidence_id="match",
                article_id=1,
                title="Revenue report",
                source_domain="alpha.example",
                url="https://alpha.example/report",
                excerpt="Northwind said revenue reached forty million dollars.",
            ),
            Evidence(
                evidence_id="other",
                article_id=2,
                title="Transport",
                source_domain="beta.example",
                url="javascript:alert(1)",
                excerpt="The train leaves tomorrow.",
                is_near_duplicate=True,
            ),
        ],
        statements=[
            SummaryStatement(
                section=SummarySection.NEW_DEVELOPMENTS,
                text="Northwind said revenue reached forty million dollars.",
                evidence_ids=["match", "other", "missing"],
            ),
            SummaryStatement(
                section=SummarySection.NEW_DEVELOPMENTS,
                text="The train leaves tomorrow.",
                evidence_ids=["other"],
            ),
        ],
    )


def test_real_generated_summary_api_audit_is_complete_and_read_only(
    api_client: TestClient,
    populated_session: Session,
) -> None:
    story_id = populated_session.query(StoryCluster.id).first()[0]
    statements = []
    engine = get_engine()

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.lstrip().split()[0].upper())

    event.listen(engine, "before_cursor_execute", capture)
    try:
        response = api_client.post(f"/summaries/story/{story_id}", json={"max_per_section": 20})
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert response.status_code == 200
    body = response.json()
    assert body["citation_coverage"] == 1
    audit = body["citation_audit"]
    assert audit["schema_version"] == 1
    assert audit["statement_count"] == len(body["summary"]["statements"]) > 0
    assert audit["fully_resolved_statements"] == audit["statement_count"]
    assert audit["reference_count"] == audit["resolved_reference_count"]
    assert audit["summary_generated_at"] == body["summary"]["generated_at"]
    assert audit["evidence_records"] == body["summary"]["evidence"]
    index = {e["evidence_id"]: e for e in body["summary"]["evidence"]}
    for source, row in zip(body["summary"]["statements"], audit["statements"], strict=True):
        assert row["text"] == source["text"]
        assert [c["evidence_id"] for c in row["citations"]] == list(
            dict.fromkeys(source["evidence_ids"])
        )
        for citation in row["citations"]:
            assert citation["evidence"] == index[citation["evidence_id"]]
    assert statements and set(statements) <= {"SELECT", "PRAGMA"}


def test_api_does_not_silently_remove_broken_or_irrelevant_references(
    api_client: TestClient,
    populated_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    story_id = populated_session.query(StoryCluster.id).first()[0]
    item = damaged_summary(story_id)
    monkeypatch.setattr(ExtractiveSummarizer, "summarize", lambda self, sid: item)
    response = api_client.post(f"/summaries/story/{story_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["citation_coverage"] == 0.5
    audit = body["citation_audit"]
    assert audit["reference_count"] == 4
    assert audit["resolved_reference_count"] == 3
    assert audit["lexical_overlap_count"] == 2
    assert audit["missing_reference_count"] == 1
    assert body["summary"]["statements"][0]["evidence_ids"] == ["match", "other", "missing"]


def test_empty_and_unknown_story_contract(
    api_client: TestClient, populated_session: Session
) -> None:
    story = StoryCluster(display_title="Empty")
    populated_session.add(story)
    populated_session.commit()
    body = api_client.post(f"/summaries/story/{story.id}").json()
    assert body["citation_audit"]["statements"] == []
    assert body["citation_audit"]["reference_count"] == 0
    assert body["citation_coverage"] == 0
    assert api_client.post("/summaries/story/999999").status_code == 404


def test_story_inspector_selection_live_changes_and_full_download(
    populated_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    download_data = []
    original_download = st.download_button

    def capture_download(*args, **kwargs):
        download_data.append(kwargs["data"])
        return original_download(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_download)

    story_id = populated_session.query(StoryCluster.id).first()[0]
    item = damaged_summary(story_id)
    monkeypatch.setattr(ExtractiveSummarizer, "summarize_bundle", lambda self, bundle: item)
    source = (ROOT / "app/streamlit_app.py").read_text().rsplit("\nmain()", 1)[0]
    source += f'\nst.session_state["story_id"] = {story_id}\npage_story_detail()\n'
    test = AppTest.from_string(source).run(timeout=30)
    assert not test.exception
    assert any("3/4 citation IDs resolved" in row.value for row in test.markdown)
    assert any("missing evidence" in row.value for row in test.markdown)
    assert any("low overlap" in row.value for row in test.markdown)
    assert any(row.value == item.statements[0].text for row in test.text)
    links = test.get("link_button")
    assert len(links) == 1
    assert links[0].proto.url == "https://alpha.example/report"
    downloads = test.get("download_button")
    assert len(downloads) == 1
    payload = json.loads(download_data[-1])
    assert len(payload["statements"]) == 2
    assert payload["reference_count"] == 4
    selector = next(row for row in test.selectbox if row.label == "Summary statement")
    selector.select(1).run()
    assert not test.exception
    assert any(row.value == "The train leaves tomorrow." for row in test.text)
    assert not test.get("link_button")  # unsafe URL remains plain metadata
    selected_payload = json.loads(download_data[-1])
    assert selected_payload.pop("generated_at")
    assert payload.pop("generated_at")
    assert selected_payload == payload
    item.statements.pop()
    test.run()
    assert not test.exception
    assert next(row for row in test.selectbox if row.label == "Summary statement").value == 0
    item.statements = []
    test.run()
    assert not test.exception
    assert any("No summary statements" in row.value for row in test.info)
    assert test.get("download_button")
