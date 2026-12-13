"""Actual dossier download controls, lazy preparation and story selection."""

from pathlib import Path

import pytest

from tests.integration.test_story_dossier import add_claim, add_evidence, seed


def app_test(*, detail=False):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    # Import the real view without also running the unrelated default Stories page.
    # Older AppTest versions cannot round-trip that page's single-select pills.
    code = (
        "import runpy\nfrom types import SimpleNamespace\nfrom unittest.mock import patch\n"
        "with patch('streamlit.navigation', return_value=SimpleNamespace(run=lambda: None)):\n"
        f"    view = runpy.run_path({str(path)!r})\n"
    )
    if detail:
        code += "view['page_story_detail']()"
    else:
        code += (
            "from newstrace.db import session_scope\n"
            "from newstrace.stories import load_story\n"
            "with session_scope() as session:\n"
            "    view['render_dossier_export'](session, load_story(session, 1))\n"
        )
    return AppTest.from_string(code, default_timeout=30).run()


def downloads(monkeypatch):
    st = pytest.importorskip("streamlit")
    captured = []
    original = st.download_button

    def capture(label, data, **kwargs):
        captured.append((label, data, kwargs))
        return original(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    return captured


def test_preparation_is_lazy_and_downloads_share_one_capture(session, monkeypatch):
    from newstrace import dossier

    seed(session)
    add_claim(session, 1)
    add_evidence(session, 1, 1)
    session.commit()
    captured = downloads(monkeypatch)
    original = dossier.build_dossier
    calls = []

    def tracked(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(dossier, "build_dossier", tracked)
    app = app_test()
    assert not app.exception
    assert calls == captured == []
    app.button(key="dossier_prepare_1").click().run()
    assert not app.exception
    assert len(calls) == 1
    assert [item[0] for item in captured] == ["Download JSON", "Download Markdown"]
    payload = dossier.StoryDossier.model_validate_json(captured[0][1])
    assert captured[1][1] == dossier.dossier_markdown(payload)
    assert captured[0][2]["file_name"] == "story-1.json"
    assert captured[1][2]["file_name"] == "story-1.md"
    assert all(item[2]["on_click"] == "ignore" for item in captured)
    assert len(app.get("download_button")) == 2
    assert any("3 story reports · 1 stored claims" in caption.value for caption in app.caption)
    # A new render requires a fresh preparation; it cannot show stale artifacts.
    app.run()
    assert not app.exception
    assert len(calls) == 1
    assert len(app.get("download_button")) == 0


def test_real_story_page_selection_cannot_download_previous_story(session, monkeypatch):
    import json

    seed(session)
    add_claim(session, 1)
    add_evidence(session, 1, 1)
    session.commit()
    captured = downloads(monkeypatch)
    app = app_test(detail=True)
    assert not app.exception
    app.selectbox(key="story_id").select(1).run()
    app.button(key="dossier_prepare_1").click().run()
    assert not app.exception
    assert json.loads(captured[-2][1])["story"]["id"] == 1
    app.selectbox(key="story_id").select(2).run()
    assert not app.exception
    assert len(app.get("download_button")) == 0
    app.button(key="dossier_prepare_2").click().run()
    assert not app.exception
    data = json.loads(captured[-2][1])
    assert data["story"]["id"] == 2
    assert data["articles"] == data["claims"] == []
    assert captured[-2][2]["file_name"] == "story-2.json"
    assert "No stored claims" in captured[-1][1]
    assert any(
        "not verified" in text or "verified source" in text
        for text in [c.value for c in app.caption]
    )


def test_preparation_refreshes_committed_evidence(session, monkeypatch):
    import json

    seed(session)
    captured = downloads(monkeypatch)
    app = app_test()
    app.button(key="dossier_prepare_1").click().run()
    assert not app.exception
    assert json.loads(captured[-2][1])["claims"] == []
    add_claim(session, 1)
    add_evidence(session, 1, 1)
    session.commit()
    app.button(key="dossier_prepare_1").click().run()
    assert not app.exception
    assert len(json.loads(captured[-2][1])["claims"]) == 1
