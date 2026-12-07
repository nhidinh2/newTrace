"""Real Sources view filters, chain selection and honest empty/error states."""

from pathlib import Path

import pytest

from tests.integration.test_story_provenance import store_story
from tests.unit.test_provenance import report


def provenance_app(*, detail=False):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    code = f"import runpy\nview = runpy.run_path({str(path)!r})\n"
    if detail:
        code += "view['page_story_detail']()"
    else:
        code += (
            "from newstrace.db import session_scope\n"
            "from newstrace.stories import load_story\n"
            "with session_scope() as session:\n"
            "    view['render_copy_provenance'](session, load_story(session, 1))\n"
        )
    return AppTest.from_string(code, default_timeout=30).run()


def audit_frame(app):
    return next(frame.value for frame in app.dataframe if "Links to reference" in frame.value)


def chain_frame(app):
    return next(frame.value for frame in app.dataframe if "Step" in frame.value)


def test_sources_view_is_integrated_and_filters_preserve_context(session):
    store_story(
        session, [report(1), report(2, 1, copy=True), report(3, 2, copy=True), report(4, copy=True)]
    )
    app = provenance_app(detail=True)
    assert not app.exception
    assert "Sources" in [tab.label for tab in app.tabs]
    assert {metric.label: metric.value for metric in app.metric}["Marked copies"] == "3"
    assert {metric.label: metric.value for metric in app.metric}["Resolved copies"] == "2"
    assert {metric.label: metric.value for metric in app.metric}["Unresolved copies"] == "1"
    assert audit_frame(app)["Report ID"].tolist() == [1, 2, 3, 4]
    assert any("not proof of authorship" in item.value for item in app.caption)
    app.selectbox(key="provenance_article_1").select(3).run()
    assert not app.exception
    assert chain_frame(app)["Report ID"].tolist() == [3, 2, 1]
    assert chain_frame(app)["In story"].tolist() == [True, True, True]
    assert any("not a verified original" in item.value for item in app.info)
    app.selectbox(key="provenance_filter_1").select("Unresolved copies").run()
    assert not app.exception
    assert audit_frame(app)["Report ID"].tolist() == [4]
    assert app.selectbox(key="provenance_article_1").value == 4
    assert any("missing or unset" in item.value for item in app.warning)
    app.selectbox(key="provenance_filter_1").select("Marked copies").run()
    assert audit_frame(app)["Report ID"].tolist() == [2, 3, 4]


def test_empty_story_and_empty_filter(session):
    store_story(session, [])
    app = provenance_app()
    assert not app.exception
    assert any("No reports in this story" in item.value for item in app.info)
    assert not app.selectbox
    session.add(report(1))
    session.flush()
    from newstrace.models import ClusterMembership

    session.add(ClusterMembership(story_cluster_id=1, article_id=1))
    session.commit()
    app.run()
    assert not app.exception
    app.selectbox(key="provenance_filter_1").select("Unresolved copies").run()
    assert not app.exception
    assert any("No reports match" in item.value for item in app.info)
    assert not app.dataframe


@pytest.mark.parametrize(
    ("articles", "message"),
    [
        ([report(1, 2, copy=True), report(2, 1, copy=True)], "Cycle detected"),
        ([report(1, 2), report(2)], "without a copy flag"),
    ],
)
def test_cycle_and_unflagged_links_have_explicit_warnings(session, articles, message):
    store_story(session, articles)
    app = provenance_app()
    assert not app.exception
    assert any(message in item.value for item in app.warning)
    assert not app.get("vega_lite_chart")


def test_outside_story_parent_has_link_and_boundary_notice(session):
    session.add(report(10))
    session.commit()
    store_story(session, [report(1, 10, copy=True)])
    app = provenance_app()
    assert not app.exception
    assert chain_frame(app)["Report ID"].tolist() == [1, 10]
    assert chain_frame(app)["In story"].tolist() == [True, False]
    assert chain_frame(app)["URL"].tolist()[-1] == "https://source.example/report/10"
    assert any("ancestors were not inspected" in item.value for item in app.info)
    assert {metric.label: metric.value for metric in app.metric}["Unresolved copies"] == "1"


def test_long_chain_preview_and_chart_family_cap(session):
    articles = [report(i) for i in range(1, 14)]
    articles.extend(report(i + 20, i, copy=True) for i in range(1, 14))
    articles.extend(report(i, i - 1 if i > 100 else 1, copy=True) for i in range(100, 128))
    store_story(session, articles)
    app = provenance_app()
    assert not app.exception
    assert any("12 of 13" in item.value for item in app.caption)
    assert len(app.get("vega_lite_chart")) == 1
    app.selectbox(key="provenance_article_1").select(127).run()
    assert not app.exception
    assert len(chain_frame(app)) == 25
    assert audit_frame(app).set_index("Report ID").loc[127, "Links to reference"] == 28
    assert any("Preview limited to 25" in item.value for item in app.info)


def test_selected_report_disappearing_resets_chain_selection(session):
    from sqlalchemy import delete

    from newstrace.models import ClusterMembership

    store_story(session, [report(1), report(2, 1, copy=True)])
    app = provenance_app()
    app.selectbox(key="provenance_article_1").select(2).run()
    assert not app.exception
    session.execute(delete(ClusterMembership).where(ClusterMembership.article_id == 2))
    session.commit()
    app.run()
    assert not app.exception
    assert app.selectbox(key="provenance_article_1").value == 1
    assert audit_frame(app)["Report ID"].tolist() == [1]
