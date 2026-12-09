"""The actual Health view explains encoder coverage and pages live inventory."""

from pathlib import Path

import pytest
from sqlalchemy import delete

from newstrace.models import EmbeddingRecord
from tests.integration.test_embedding_coverage import add_reports, add_vector


def health_app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    return AppTest.from_string(
        f"import runpy\nrunpy.run_path({str(path)!r})['page_health']()",
        default_timeout=30,
    ).run()


def inventory_frame(app):
    return next(frame.value for frame in app.dataframe if "Fit" in frame.value.columns)


def test_health_empty_embedding_coverage(session) -> None:
    app = health_app()
    assert not app.exception
    assert any("No stored reports to audit" in item.value for item in app.info)
    assert any(
        item.label == "Matching full vectors" and item.value == "0 / 0" for item in app.metric
    )
    assert any("No stored vector representations" in item.value for item in app.info)
    assert not app.number_input


def test_health_distinguishes_unembedded_and_other_models(session) -> None:
    articles = add_reports(session, 3)
    add_vector(session, articles[0], model="hashing-ngram-v1-384", dimension=384, blob=b"\0" * 1536)
    add_vector(session, articles[1], model="foreign")
    session.commit()
    app = health_app()
    assert not app.exception
    metrics = {item.label: item.value for item in app.metric}
    assert metrics["Matching full vectors"] == "1 / 3"
    assert metrics["Missing matching full"] == "2"
    assert metrics["No vector records"] == "1"
    assert any("BM25 or TF-IDF" in item.value for item in app.warning)
    assert any("not a guarantee" in item.value for item in app.caption)
    assert any("Detected copies covered: 1 / 1" in item.value for item in app.caption)
    assert inventory_frame(app)["Model"].tolist() == ["foreign", "hashing-ngram-v1-384"]


def test_health_full_coverage_has_no_gap_warning(populated_session) -> None:
    app = health_app()
    assert not app.exception
    assert any(
        item.label == "Matching full vectors" and item.value == "4 / 4" for item in app.metric
    )
    assert not any("lack a matching full vector" in item.value for item in app.warning)
    assert inventory_frame(app)["Reports"].tolist() == [4]


def test_health_embedding_paging_size_changes_and_live_shrink(session) -> None:
    for i, article in enumerate(add_reports(session, 31)):
        add_vector(session, article, model=f"model-{i:02}")
    session.commit()
    app = health_app()
    assert not app.exception
    assert len(inventory_frame(app)) == 25
    app.number_input(key="embedding_page").set_value(2).run()
    assert not app.exception
    assert inventory_frame(app)["Model"].tolist() == [f"model-{i:02}" for i in range(25, 31)]
    app.selectbox(key="embedding_size").select(10).run()
    assert not app.exception
    assert app.number_input(key="embedding_page").value == 1
    app.number_input(key="embedding_page").set_value(4).run()
    assert len(inventory_frame(app)) == 1
    session.execute(delete(EmbeddingRecord).where(EmbeddingRecord.id > 3))
    session.commit()
    app.run()
    assert not app.exception
    assert app.number_input(key="embedding_page").value == 1
    assert len(inventory_frame(app)) == 3
    assert any("of 3" in item.value for item in app.caption)
    # Corpus denominator stays global when inventory shrinks to zero.
    session.execute(delete(EmbeddingRecord))
    session.commit()
    app.run()
    assert not app.exception
    assert any(item.label == "No vector records" and item.value == "31" for item in app.metric)
    assert any("No stored vector representations" in item.value for item in app.info)


def test_health_handles_rows_disappearing_during_read(session, monkeypatch) -> None:
    from newstrace import embedding_coverage

    add_vector(session, add_reports(session, 1)[0])
    session.commit()
    read = embedding_coverage.embedding_coverage

    def changed(*args, **kwargs):
        return read(*args, **kwargs).model_copy(update={"representations": []})

    monkeypatch.setattr(embedding_coverage, "embedding_coverage", changed)
    app = health_app()
    assert not app.exception
    assert any("Embedding inventory changed while reading" in item.value for item in app.info)
