"""Replay saved transforms without losing geometry or fit provenance."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from newstrace.representations.projection import METHODS, load_projector, make_projector


@pytest.fixture
def matrix() -> np.ndarray:
    return np.random.default_rng(17).normal(size=(12, 16)).astype(np.float32)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("suffix", [".json", ".joblib", ".artifact"])
def test_artifact_replays_transform_and_identity(
    method: str, normalize: bool, suffix: str, matrix: np.ndarray, tmp_path: Path
) -> None:
    projector = make_projector(method, 8, random_seed=23)
    projector.normalize_output = normalize
    projector.meta["fit_corpus"] = {"name": "synthetic", "revision": 2}
    projector.fit(matrix[:8])
    heldout = matrix[8:] * 3
    expected = projector.transform(heldout)
    path = tmp_path / "nested" / f"projector{suffix}"
    projector.save(path)
    before = path.read_bytes()

    restored = load_projector(path)

    assert path.read_bytes() == before
    assert restored.fitted
    assert restored.method == method
    assert restored.dimension == projector.dimension
    assert restored.random_seed == 23
    assert restored.normalize_output is normalize
    assert restored.meta == projector.meta
    assert restored.fit_version("source", 8) == projector.fit_version("source", 8)
    actual = restored.transform(heldout)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    if normalize:
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=1e-6)
    else:
        assert np.linalg.norm(actual, axis=1).max() > 2


@pytest.mark.parametrize("method", METHODS)
def test_normalization_has_a_distinct_fit_identity(method: str, matrix: np.ndarray) -> None:
    normalized = make_projector(method, 8).fit(matrix)
    raw = make_projector(method, 8).fit(matrix)
    raw.normalize_output = False
    assert normalized.fit_version("source", 12) != raw.fit_version("source", 12)


def test_default_fit_identity_stays_compatible() -> None:
    # Recorded from the pre-format-version implementation, rather than a second hash formula.
    projector = make_projector("svd", 16)
    assert projector.fit_version("model", 60) == "d5d0013a3a23777e"


def test_capped_dimension_provenance_survives_reload(matrix: np.ndarray, tmp_path: Path) -> None:
    projector = make_projector("svd", 64, random_seed=123).fit(matrix)
    path = tmp_path / "capped.joblib"
    projector.save(path)
    restored = load_projector(path)
    assert restored.dimension == 11
    assert restored.meta == {"requested_dimension": 64}
    assert restored.fit_version("source", 12) == projector.fit_version("source", 12)


@pytest.mark.parametrize("suffix", [".json", ".joblib", ".artifact"])
def test_legacy_identity_uses_historical_defaults(suffix: str, tmp_path: Path) -> None:
    path = tmp_path / f"identity{suffix}"
    path.write_text('  \n{"method": "full", "dimension": 3}', encoding="utf-8")
    before = path.read_bytes()
    restored = load_projector(path)
    assert restored.fitted
    assert restored.method == "full"
    assert restored.dimension == 3
    assert restored.random_seed == 549
    assert restored.meta == {}
    assert restored.normalize_output is True
    np.testing.assert_allclose(restored.transform(np.array([[3, 0, 4]])), [[0.6, 0, 0.8]])
    assert path.read_bytes() == before


@pytest.mark.parametrize("method", ["svd", "gaussian_rp", "sparse_rp"])
@pytest.mark.parametrize("minimal", [True, False])
def test_legacy_sklearn_artifacts_remain_replayable(
    method: str, minimal: bool, matrix: np.ndarray, tmp_path: Path
) -> None:
    projector = make_projector(method, 8, random_seed=23).fit(matrix)
    payload = {"method": method, "dimension": 8, "model": projector.model}
    if not minimal:
        payload.update(random_seed=23, meta={"corpus": "legacy"})
    path = tmp_path / "legacy.joblib"
    joblib.dump(payload, path)
    restored = load_projector(path)
    assert restored.random_seed == (549 if minimal else 23)
    assert restored.meta == ({} if minimal else {"corpus": "legacy"})
    assert restored.normalize_output is True
    np.testing.assert_allclose(
        restored.transform(matrix), projector.transform(matrix), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("existing", [True, False])
def test_unfitted_save_does_not_publish_or_overwrite_an_artifact(
    method: str, existing: bool, tmp_path: Path
) -> None:
    path = tmp_path / "projector.artifact"
    if existing:
        path.write_bytes(b"previous artifact")
    with pytest.raises(RuntimeError, match="must be fitted"):
        make_projector(method, 8).save(path)
    if existing:
        assert path.read_bytes() == b"previous artifact"
    else:
        assert not path.exists()


@pytest.mark.parametrize("json_format", [True, False])
def test_future_format_versions_fail_explicitly(json_format: bool, tmp_path: Path) -> None:
    payload = {"format_version": 999, "method": "full", "dimension": 3}
    path = tmp_path / ("future.json" if json_format else "future.joblib")
    if json_format:
        path.write_text(json.dumps(payload), encoding="utf-8")
    else:
        joblib.dump(payload, path)
    with pytest.raises(ValueError, match="unsupported projector artifact format"):
        load_projector(path)


def test_legacy_unfitted_model_cannot_be_marked_fitted(tmp_path: Path) -> None:
    path = tmp_path / "unfitted.joblib"
    joblib.dump({"method": "svd", "dimension": 8, "model": None}, path)
    with pytest.raises(ValueError, match="fitted model"):
        load_projector(path)
