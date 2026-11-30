"""Stored corpus vectors and reloaded query transforms retain one fit identity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from newstrace.models import ProjectionArtifact
from newstrace.representations.projection import make_projector
from newstrace.representations.registry import load_vectors, store_vectors
from newstrace.retrieval import index as index_module
from newstrace.retrieval.exact import DenseRetriever


@pytest.mark.parametrize("method", ["svd", "gaussian_rp", "sparse_rp"])
def test_rebuilt_search_indexes_replay_both_normalization_modes(
    method: str, populated_session: Session, tmp_path: Path
) -> None:
    session = populated_session
    full = load_vectors(session, method="full")
    projectors = [make_projector(method, 8, random_seed=23).fit(full.matrix) for _ in range(2)]
    projectors[1].normalize_output = False
    versions = [p.fit_version("source", len(full)) for p in projectors]
    assert len(set(versions)) == 2

    for projector, version in zip(projectors, versions, strict=True):
        path = tmp_path / f"{version}.joblib"
        projector.save(path)
        session.add(
            ProjectionArtifact(
                method=method,
                dimension=projector.dimension,
                fit_version=version,
                source_model="source",
                random_seed=23,
                fit_article_count=len(full),
                path=str(path),
            )
        )
        store_vectors(
            session,
            full.article_ids,
            projector.transform(full.matrix),
            model_name="source",
            method=method,
            fit_version=version,
        )
    session.commit()
    assert len(session.scalars(select(ProjectionArtifact)).all()) == 2

    try:
        index_module.invalidate()
        query_vectors = []
        for original, version in zip(projectors, versions, strict=True):
            stored = load_vectors(session, method=method, fit_version=version)
            np.testing.assert_allclose(
                stored.matrix, original.transform(full.matrix), rtol=1e-5, atol=1e-6
            )
            replayed = index_module.get_index(
                session, method=method, dimension=original.dimension, fit_version=version
            )
            assert replayed is not None
            assert replayed.projector is not original
            assert replayed.projector.normalize_output is original.normalize_output
            assert replayed.projector.fit_version("source", len(full)) == version
            live = DenseRetriever(
                full.article_ids,
                original.transform(full.matrix),
                method=method,
                projector=original,
            )
            query = "Atlas 3 agent model benchmark"
            actual = replayed.embed_query(query)
            query_vectors.append(actual)
            np.testing.assert_allclose(actual, live.embed_query(query), rtol=1e-5, atol=1e-6)
            expected_hits = live.search(query, k=len(full))
            replayed_hits = replayed.search(query, k=len(full))
            assert [h.article_id for h in replayed_hits] == [h.article_id for h in expected_hits]
            np.testing.assert_allclose(
                [h.score for h in replayed_hits], [h.score for h in expected_hits], atol=1e-6
            )
        assert not np.allclose(query_vectors[0], query_vectors[1])
    finally:
        index_module.invalidate()
