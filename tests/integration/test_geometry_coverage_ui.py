"""Saved geometry coverage stays visible for current and historical runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from newstrace.config import get_settings


@pytest.mark.parametrize("counts", [True, False])
def test_geometry_coverage_dashboard(session, counts):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    root = get_settings().resolve(get_settings().artifacts_dir) / "experiments" / "saved"
    root.mkdir(parents=True)
    row = {"method": "full", "dimension": 2, "distortion_mean_abs_cosine_error": 0.0}
    if counts:
        row.update(
            distortion_pairs_evaluated=0,
            distortion_zero_distance_pairs=3,
            distortion_max_zero_distance_projected_distance=2,
            distortion_cosine_pairs_sampled=3,
        )
    path = root / "metrics.json"
    path.write_text(json.dumps({"results": [row]}))
    before = path.read_bytes()
    app_path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    app = AppTest.from_string(
        f"import runpy\nrunpy.run_path({str(app_path)!r})['page_experiments']()",
        default_timeout=30,
    ).run()
    assert not app.exception
    frame = app.dataframe[1].value
    if counts:
        assert frame["distortion_pairs_evaluated"].tolist() == [0]
        assert frame["distortion_zero_distance_pairs"].tolist() == [3]
    else:
        assert "distortion_pairs_evaluated" not in frame
    assert any("Zero evaluated pairs means no measurement" in c.value for c in app.caption)
    assert path.read_bytes() == before
