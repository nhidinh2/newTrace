"""Deterministic story decisions with fixed persisted IDs and inputs."""

from datetime import UTC, datetime, timedelta, timezone
from itertools import permutations

import numpy as np
import pytest
from sqlalchemy import select

from newstrace.clustering.online import Assignment, OnlineClusterer
from newstrace.models import Article, ClusterMembership, StoryCluster
from newstrace.pipeline import index_articles
from newstrace.representations.embedder import from_blob, to_blob
from tests.conftest import BASE_TIME


def article(session, number, *, published=BASE_TIME):
    row = Article(
        id=number,
        url=f"https://d{number}.example/a",
        canonical_url=f"https://d{number}.example/a",
        source_domain=f"d{number}.example",
        title="Atlas launch",
        published_at=published,
        normalized_text_hash=str(number),
        normalized_title_hash=str(number),
    )
    session.add(row)
    session.flush()
    return row


def stories(session, *, zero=False, clipped=False):
    rows = [
        StoryCluster(
            id=i,
            display_title="Atlas launch",
            centroid_blob=to_blob(np.array([0.0, 0.0] if zero else [1.0, 0.0], dtype=np.float32)),
            centroid_dimension=2,
            centroid_version=1,
            article_count=1,
            first_published_at=BASE_TIME,
            last_published_at=BASE_TIME,
            extra={"title_tokens": ["atlas", "launch"] if clipped else []},
        )
        for i in [7, 19, 41]
    ]
    session.add_all(rows)
    session.flush()
    return rows


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("kind", ["cosine", "clipped", "zero"])
def test_tied_candidates_choose_smallest_persisted_id(session, monkeypatch, order, kind):
    rows = stories(session, zero=kind == "zero", clipped=kind == "clipped")
    incoming = article(session, 100)
    clusterer = OnlineClusterer(session, threshold=0.0)
    monkeypatch.setattr(clusterer, "candidate_clusters", lambda *_: [rows[i] for i in order])
    vector = np.array([1.0, 0.0], dtype=np.float32)
    result = clusterer.assign(incoming, vector)
    assert result.story_id == 7
    assert not result.created_new
    session.commit()
    session.expire_all()
    membership = session.scalar(
        select(ClusterMembership).where(ClusterMembership.article_id == incoming.id)
    )
    assert membership.story_cluster_id == 7
    before = session.get(StoryCluster, 7).article_count
    assert clusterer.assign(incoming, vector).story_id == 7
    assert session.get(StoryCluster, 7).article_count == before


def test_strictly_better_score_wins_even_below_rounding_precision(session, monkeypatch):
    rows = stories(session)
    incoming = article(session, 100)
    clusterer = OnlineClusterer(session, threshold=0.5)
    monkeypatch.setattr(clusterer, "candidate_clusters", lambda *_: rows)
    scores = {7: 0.8, 19: 0.8 + 1e-12, 41: 0.7}
    monkeypatch.setattr(clusterer, "score", lambda a, v, c, **kw: scores[c.id])
    result = clusterer.assign(incoming, np.array([1.0, 0.0], dtype=np.float32))
    assert result.story_id == 19
    assert result.similarity == scores[19]


def test_duplicate_parent_precedes_tied_candidate_policy(session, monkeypatch):
    rows = stories(session)
    parent = article(session, 100)
    session.add(ClusterMembership(article_id=parent.id, story_cluster_id=41, similarity=0.9))
    copy = article(session, 101)
    copy.is_near_duplicate = True
    copy.duplicate_of_article_id = parent.id
    session.flush()
    clusterer = OnlineClusterer(session, threshold=1.01)
    monkeypatch.setattr(clusterer, "candidate_clusters", lambda *_: pytest.fail("copy scored"))
    result = clusterer.assign(copy, np.array([1.0, 0.0], dtype=np.float32))
    assert result.story_id == rows[-1].id
    assert result.method == "duplicate_link"


def test_ties_below_threshold_still_create_story(session, monkeypatch):
    rows = stories(session, zero=True)
    incoming = article(session, 100)
    clusterer = OnlineClusterer(session, threshold=0.5)
    monkeypatch.setattr(clusterer, "candidate_clusters", lambda *_: rows[::-1])
    result = clusterer.assign(incoming, np.array([1.0, 0.0], dtype=np.float32))
    assert result.created_new
    assert result.story_id not in {r.id for r in rows}


@pytest.mark.parametrize("order", [(3, 2, 1, 0), (1, 3, 0, 2)])
def test_batch_order_is_utc_then_id_with_undated_last_and_vectors_aligned(
    session,
    monkeypatch,
    order,
):
    rows = [
        article(session, 10, published=None),
        article(session, 20, published=None),
        article(session, 30, published=BASE_TIME.replace(tzinfo=None)),
        article(session, 40, published=BASE_TIME.astimezone(timezone(timedelta(hours=-6)))),
    ]
    vectors = {row.id: np.array([row.id, 1.0], dtype=np.float32) for row in rows}
    clusterer = OnlineClusterer(session, threshold=1.01)
    seen = []

    def capture(a, vector):
        seen.append(a.id)
        np.testing.assert_array_equal(vector, vectors[a.id])
        return Assignment(a.id, 1, 1.0, True)

    monkeypatch.setattr(clusterer, "assign", capture)
    shuffled = [rows[i] for i in order]
    result = clusterer.assign_many(shuffled, np.stack([vectors[a.id] for a in shuffled]))
    assert seen == [30, 40, 10, 20]
    assert [r.article_id for r in result] == seen


def test_index_pipeline_does_not_place_undated_before_future_publication(session, monkeypatch):
    # A wall-clock sort used to place the undated report before this dated one.
    undated = article(session, 10, published=None)
    dated = article(session, 20, published=datetime(9999, 1, 1, tzinfo=UTC))
    seen = []
    original = OnlineClusterer.assign

    def capture(self, a, vector):
        seen.append(a.id)
        return original(self, a, vector)

    monkeypatch.setattr(OnlineClusterer, "assign", capture)
    result = index_articles(session, [undated.id, dated.id], extract_claims=False)
    assert seen == [20, 10]
    assert result.assigned == 2
    assert session.query(ClusterMembership).count() == 2


def test_empty_batch(session):
    assert (
        OnlineClusterer(session, threshold=0.5).assign_many([], np.empty((0, 2), dtype=np.float32))
        == []
    )


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_undated_batch_replay_persists_same_memberships_and_centroids(session, order):
    rows = [article(session, i, published=None) for i in [10, 20, 30]]
    vectors = np.array([[1.0, 0.0], [0.5, np.sqrt(0.75)], [-1.0, 0.0]], dtype=np.float32)
    clusterer = OnlineClusterer(session, threshold=0.4)
    clusterer.title_weight = clusterer.entity_weight = 0.0
    results = clusterer.assign_many([rows[i] for i in order], vectors[list(order)])
    assert [r.article_id for r in results] == [10, 20, 30]
    assert [r.story_id for r in results] == [1, 1, 2]
    session.commit()
    session.expire_all()
    stored = session.scalars(select(ClusterMembership).order_by(ClusterMembership.article_id)).all()
    assert [(m.article_id, m.story_cluster_id) for m in stored] == [(10, 1), (20, 1), (30, 2)]
    first = session.get(StoryCluster, 1)
    assert first.article_count == 2
    np.testing.assert_allclose(from_blob(first.centroid_blob, 2), [np.sqrt(0.75), 0.5], atol=1e-7)
    assert session.get(StoryCluster, 2).article_count == 1
