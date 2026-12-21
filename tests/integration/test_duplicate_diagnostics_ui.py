"""The Health view distinguishes bounded duplicate checks from missing telemetry."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from newstrace.config import get_settings
from newstrace.ingestion.pipeline import IngestOptions, run_ingestion
from newstrace.models import IngestionRun
from tests.integration.test_corpus_coverage_ui import health_app
from tests.integration.test_duplicate_candidates import HEADLINE, _raw, _store


def diagnostic_app(run_id: int | None):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    return AppTest.from_string(
        f"""import runpy
from newstrace.db import session_scope
from newstrace.models import IngestionRun
render = runpy.run_path({str(path)!r})['render_duplicate_detection']
run_id = {run_id!r}
with session_scope() as session:
    render(session.get(IngestionRun, run_id) if run_id is not None else None)
""",
        default_timeout=30,
    ).run()


@pytest.mark.parametrize("size", [1, 3])
def test_health_warns_only_when_candidates_were_omitted(session: Session, size: int) -> None:
    for i in range(size):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News", excerpt=""))
    session.commit()
    run, _ = run_ingestion(
        session,
        IngestOptions(index=False),
        settings=get_settings().model_copy(update={"near_duplicate_max_candidates": 1}),
        raw_articles=[_raw(99)],
    )
    app = health_app()
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Near-duplicate checks"] == "1"
    assert metrics["Candidate comparisons"] == "1"
    assert metrics["Truncated checks"] == str(int(size > 1))
    assert metrics["Truncated without a match"] == "0"
    warnings = [item.value for item in app.warning if "outside the scoring budget" in item.value]
    assert bool(warnings) is (size > 1)
    assert any(f"Latest run {run.id}:" in item.value for item in app.caption)
    assert any("does not establish a missed duplicate" in item.value for item in app.caption)


def test_unmatched_truncation_is_visible(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(2):
        _store(session, _raw(i, title=f"{HEADLINE} | Daily News", excerpt=""))
    session.commit()
    monkeypatch.setattr("newstrace.ingestion.deduplicate.title_similarity", lambda *_: 0)
    run, _ = run_ingestion(
        session,
        IngestOptions(index=False),
        settings=get_settings().model_copy(update={"near_duplicate_max_candidates": 1}),
        raw_articles=[_raw(99)],
    )
    app = diagnostic_app(run.id)
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Truncated without a match"] == "1"
    assert any("1 truncated checks found no match" in item.value for item in app.warning)
    review = next(
        frame.value for frame in app.dataframe if "Report to review" in frame.value.columns
    )
    assert review["Report to review"].tolist() == ["https://publisher99.example/report"]


@pytest.mark.parametrize("kind", ["no_run", "historical", "failed", "empty"])
def test_missing_diagnostics_never_appear_as_measured_zero(session: Session, kind: str) -> None:
    run_id = None
    if kind == "historical":
        run = IngestionRun(source="fixtures", status="completed", config={})
        session.add(run)
        session.commit()
        run_id = run.id
    elif kind in {"failed", "empty"}:
        run, _ = run_ingestion(
            session,
            IngestOptions(source="unknown" if kind == "failed" else "fixtures", index=False),
            **({"raw_articles": []} if kind == "empty" else {}),
        )
        run_id = run.id
    app = diagnostic_app(run_id)
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    if kind == "empty":
        assert metrics["Near-duplicate checks"] == "0"
        assert not app.warning
    else:
        assert "Near-duplicate checks" not in metrics
        assert app.info
