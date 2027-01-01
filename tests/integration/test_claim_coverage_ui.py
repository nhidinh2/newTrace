"""Exercise the real Story page, bounded map, exclusions and complete download."""

import json
from pathlib import Path

import pytest
from sqlalchemy import delete, select

from newstrace.models import Article, Claim, ClaimEvidence, ClusterMembership
from tests.integration.test_claim_coverage import seed_map


def story_app(story_id):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    source = path.read_text().rsplit("\nmain()", 1)[0] + "\npage_story_detail()\n"
    app = AppTest.from_string(source, default_timeout=30)
    app.query_params["story"] = str(story_id)
    return app.run()


def map_frame(app):
    return next(f.value for f in app.dataframe if "Domains (all)" in f.value.columns)


def test_map_pagination_filters_inspection_and_complete_download(session, monkeypatch):
    pytest.importorskip("streamlit")
    import streamlit as st

    story_id, ids, _ = seed_map(session)
    captured = []
    original = st.download_button

    def capture(label, *args, **kwargs):
        if label == "Download complete claim evidence map (JSON)":
            captured.append(json.loads(kwargs["data"]))
        return original(label, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app = story_app(story_id)
    assert not app.exception
    prefix = f"claim_coverage_{story_id}"
    assert len(map_frame(app)) == 20
    assert len([c for c in map_frame(app).columns if c.startswith("Source · ")]) == 8
    assert len(captured[-1]["claims"]) == 45
    assert len(captured[-1]["sources"]) == 11
    assert sum(len(c["evidence"]) for c in captured[-1]["claims"]) == 180
    assert any("not that the publisher omitted" in c.value for c in app.caption)
    assert any("unknown domain" in e.label for e in app.expander)
    assert any("outside story" in e.label for e in app.expander)
    assert any("Full passage" in t.value for t in app.text)
    app.number_input(key=f"{prefix}_sources_page").set_value(2).run()
    assert not app.exception
    assert len([c for c in map_frame(app).columns if c.startswith("Source · ")]) == 3
    assert all(map_frame(app)[c].eq("—").all() for c in map_frame(app) if c.startswith("Source · "))
    app.number_input(key=f"{prefix}_claims_page").set_value(3).run()
    assert not app.exception
    assert len(map_frame(app)) == 5
    app.selectbox(key=f"{prefix}_filter").select("One domain").run()
    assert not app.exception
    assert len(map_frame(app)) == 15
    assert map_frame(app)["Domains (all)"].eq(1).all()
    assert not any(n.key == f"{prefix}_claims_page" for n in app.number_input)
    assert len(captured[-1]["claims"]) == 45
    assert app.selectbox(key=f"{prefix}_claim").value in ids
    app.selectbox(key=f"{prefix}_filter").select("Multiple domains").run()
    assert map_frame(app)["Domains (all)"].eq(2).all()
    assert any("stored stance: disputes" in c.value for c in app.caption)
    # Selected claim disappearing must reset both rows and the inspector.
    selected = app.selectbox(key=f"{prefix}_claim").value
    session.execute(delete(ClaimEvidence).where(ClaimEvidence.claim_id == selected))
    session.execute(delete(Claim).where(Claim.id == selected))
    session.commit()
    app.run()
    assert not app.exception
    assert app.selectbox(key=f"{prefix}_claim").value != selected
    assert len(captured[-1]["claims"]) == 44


def test_empty_map_no_sources_and_no_matching_filter(session):
    story_id, ids, _ = seed_map(session, claim_count=1, source_count=0)
    prefix = f"claim_coverage_{story_id}"
    app = story_app(story_id)
    assert not app.exception
    assert not any(c.startswith("Source · ") for c in map_frame(app).columns)
    assert app.selectbox(key=f"{prefix}_claim").value == ids[0]
    app.selectbox(key=f"{prefix}_filter").select("Multiple domains").run()
    assert not app.exception
    assert any("No claims match" in item.value for item in app.info)
    session.execute(delete(ClaimEvidence))
    session.execute(delete(Claim))
    session.commit()
    app.run()
    assert not app.exception
    assert any("No stored claims to map" in item.value for item in app.info)
    assert app.selectbox(key="story_id").value is not None


def test_live_source_shrink_and_unsafe_urls(session):
    story_id, _, article_ids = seed_map(session, claim_count=3)
    session.get(Article, article_ids[0]).url = "javascript:alert('unsafe')"
    session.get(Article, article_ids[11]).url = "file:///private/local.txt"
    session.get(Article, article_ids[12]).url = "https://[invalid"
    session.commit()
    app = story_app(story_id)
    prefix = f"claim_coverage_{story_id}"
    app.selectbox(key=f"{prefix}_filter").select("Multiple domains").run()
    assert not app.exception
    buttons = app.get("link_button")
    assert buttons
    assert all(
        b.proto.url.startswith("https://") and "[invalid" not in b.proto.url for b in buttons
    )
    app.number_input(key=f"{prefix}_sources_page").set_value(2).run()
    session.execute(
        delete(ClusterMembership).where(ClusterMembership.article_id.in_(article_ids[3:]))
    )
    session.commit()
    app.run()
    assert not app.exception
    assert len([c for c in map_frame(app).columns if c.startswith("Source · ")]) == 3
    assert not any(n.key == f"{prefix}_sources_page" for n in app.number_input)


def test_evidence_pages_preserve_full_passages(session):
    story_id, ids, _ = seed_map(session, claim_count=1)
    ev = session.scalars(select(ClaimEvidence).where(ClaimEvidence.claim_id == ids[0])).first()
    for i in range(12):
        session.add(
            ClaimEvidence(
                claim_id=ids[0],
                article_id=ev.article_id,
                excerpt=f"Long passage {i}" + " recorded" * 100,
            )
        )
    session.commit()
    app = story_app(story_id)
    assert not app.exception
    key = f"claim_coverage_{story_id}_{ids[0]}_evidence_page"
    app.number_input(key=key).set_value(2).run()
    assert not app.exception
    assert any(t.value == "Long passage 11" + " recorded" * 100 for t in app.text)
    assert any("Evidence 11–15 of 15" in c.value for c in app.caption)
