"""A cached matrix must belong to the database and transaction that read it."""

import subprocess
import sys
import textwrap
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import Session

from newstrace.models import Article, Base, EmbeddingRecord
from newstrace.representations.embedder import to_blob
from newstrace.representations.registry import store_vectors
from newstrace.retrieval import index
from newstrace.search import SearchRequest, search


def seed(session: Session, vector: list[float], *, article_id: int = 1) -> None:
    session.add(
        Article(
            id=article_id,
            url=f"https://example.org/{article_id}",
            canonical_url=f"https://example.org/{article_id}",
            source_domain="example.org",
            normalized_text_hash=str(article_id),
            normalized_title_hash=str(article_id),
        )
    )
    session.flush()
    store_vectors(
        session,
        [article_id],
        np.array([vector], dtype=np.float32),
        model_name="test",
        method="full",
        fit_version="identity",
    )
    session.commit()


def rewrite(session: Session, vector: list[float]) -> None:
    record = session.scalars(select(EmbeddingRecord)).one()
    record.vector_blob = to_blob(np.array(vector, dtype=np.float32))
    session.flush()


def matrix(session: Session) -> np.ndarray:
    retriever = index.get_index(session)
    assert retriever is not None
    return retriever.matrix


@pytest.fixture(autouse=True)
def clear_cache():
    index.invalidate()
    yield
    index.invalidate()


def test_same_url_does_not_mean_same_database() -> None:
    with ExitStack() as stack:
        sessions = []
        for vector in ([1.0, 0.0], [0.0, 1.0]):
            engine = create_engine("sqlite:///:memory:")
            stack.callback(engine.dispose)
            Base.metadata.create_all(engine)
            session = stack.enter_context(Session(engine))
            seed(session, vector)
            sessions.append(session)
        first = matrix(sessions[0])
        second = matrix(sessions[1])
        np.testing.assert_array_equal(first, [[1.0, 0.0]])
        np.testing.assert_array_equal(second, [[0.0, 1.0]])


@pytest.mark.parametrize("finish", ["rollback", "close", "commit"])
def test_rewrite_cache_respects_transaction_outcome(session: Session, finish: str) -> None:
    seed(session, [1.0, 0.0])
    original = matrix(session).copy()
    rewrite(session, [0.0, 1.0])
    np.testing.assert_array_equal(matrix(session), [[0.0, 1.0]])
    getattr(session, finish)()
    with Session(session.get_bind()) as reader:
        expected = [[0.0, 1.0]] if finish == "commit" else original
        np.testing.assert_array_equal(matrix(reader), expected)


def test_uncommitted_rewrite_does_not_escape_to_another_session(session: Session) -> None:
    seed(session, [1.0, 0.0])
    rewrite(session, [0.0, 1.0])
    np.testing.assert_array_equal(matrix(session), [[0.0, 1.0]])
    with Session(session.get_bind()) as reader:
        np.testing.assert_array_equal(matrix(reader), [[1.0, 0.0]])
        session.commit()
        reader.rollback()
        np.testing.assert_array_equal(matrix(reader), [[0.0, 1.0]])


def test_repeated_flush_and_savepoint_rollback(session: Session) -> None:
    seed(session, [1.0, 0.0])
    rewrite(session, [0.0, 1.0])
    np.testing.assert_array_equal(matrix(session), [[0.0, 1.0]])
    with session.begin_nested() as savepoint:
        rewrite(session, [-1.0, 0.0])
        np.testing.assert_array_equal(matrix(session), [[-1.0, 0.0]])
        savepoint.rollback()
    np.testing.assert_array_equal(matrix(session), [[0.0, 1.0]])
    session.rollback()
    np.testing.assert_array_equal(matrix(session), [[1.0, 0.0]])


def test_read_only_sessions_share_the_committed_index(session: Session) -> None:
    seed(session, [1.0, 0.0])
    first = index.get_index(session)
    session.close()
    with Session(session.get_bind()) as reader:
        assert index.get_index(reader) is first


@pytest.mark.parametrize("finish", ["rollback", "commit", "close"])
def test_private_append_does_not_mutate_shared_index(session: Session, finish: str) -> None:
    seed(session, [1.0, 0.0])
    original = index.get_index(session)
    assert original is not None
    session.add(
        Article(
            id=2,
            url="https://example.org/2",
            canonical_url="https://example.org/2",
            source_domain="example.org",
            normalized_text_hash="2",
            normalized_title_hash="2",
        )
    )
    session.flush()
    session.add(
        EmbeddingRecord(
            article_id=2,
            model_name="test",
            method="full",
            dimension=2,
            fit_version="identity",
            cache_key="second",
            vector_blob=to_blob(np.array([0.0, 1.0], dtype=np.float32)),
        )
    )
    session.flush()
    private = index.get_index(session)
    assert private is not None and private is not original
    assert len(private.article_ids) == 2
    assert original.article_ids == [1]
    np.testing.assert_array_equal(original.matrix, [[1.0, 0.0]])
    with Session(session.get_bind()) as reader:
        assert index.get_index(reader) is original
    getattr(session, finish)()
    with Session(session.get_bind()) as reader:
        restored = index.get_index(reader)
        assert restored is original
        assert len(restored.article_ids) == (2 if finish == "commit" else 1)


def test_savepoint_commit_does_not_publish_outer_writes(session: Session) -> None:
    seed(session, [1.0, 0.0])
    # Establish an actual outer database transaction before SQLite's SAVEPOINT.
    rewrite(session, [0.0, 1.0])
    with session.begin_nested():
        rewrite(session, [-1.0, 0.0])
        np.testing.assert_array_equal(matrix(session), [[-1.0, 0.0]])
    with Session(session.get_bind()) as reader:
        np.testing.assert_array_equal(matrix(reader), [[1.0, 0.0]])
    np.testing.assert_array_equal(matrix(session), [[-1.0, 0.0]])
    session.rollback()
    np.testing.assert_array_equal(matrix(session), [[1.0, 0.0]])


def test_bulk_writer_can_mark_its_transaction_private(session: Session) -> None:
    seed(session, [1.0, 0.0])
    matrix(session)
    session.execute(
        update(EmbeddingRecord).values(vector_blob=to_blob(np.array([0.0, 1.0], dtype=np.float32)))
    )
    index.invalidate("full", session=session)
    np.testing.assert_array_equal(matrix(session), [[0.0, 1.0]])
    with Session(session.get_bind()) as reader:
        np.testing.assert_array_equal(matrix(reader), [[1.0, 0.0]])
    session.rollback()
    np.testing.assert_array_equal(matrix(session), [[1.0, 0.0]])


def test_externally_managed_transaction_is_not_published(session: Session) -> None:
    seed(session, [1.0, 0.0])
    engine = session.get_bind()
    session.close()
    with engine.connect() as connection:
        outer = connection.begin()
        with Session(connection) as writer:
            rewrite(writer, [0.0, 1.0])
            np.testing.assert_array_equal(matrix(writer), [[0.0, 1.0]])
            writer.commit()
            np.testing.assert_array_equal(matrix(writer), [[0.0, 1.0]])
        outer.rollback()
    with Session(engine) as reader:
        np.testing.assert_array_equal(matrix(reader), [[1.0, 0.0]])


def test_search_scores_restore_after_rolled_back_projection_write(
    populated_session: Session,
) -> None:
    request = SearchRequest(query="Northwind Atlas benchmark", top_k=10, apply_signal_rerank=False)
    original = search(populated_session, request)
    scores = {item.article.id: item.hit.score for item in original.items}
    assert max(scores.values()) > 0
    records = list(populated_session.scalars(select(EmbeddingRecord)))
    store_vectors(
        populated_session,
        [record.article_id for record in records],
        np.zeros((len(records), records[0].dimension), dtype=np.float32),
        model_name=records[0].model_name,
        method="full",
        fit_version="identity",
    )
    pending = search(populated_session, request)
    assert {item.article.id: item.hit.score for item in pending.items} == dict.fromkeys(scores, 0.0)
    with Session(populated_session.get_bind()) as reader:
        visible = search(reader, request)
        assert {item.article.id: item.hit.score for item in visible.items} == pytest.approx(scores)
    populated_session.rollback()
    restored = search(populated_session, request)
    assert {item.article.id: item.hit.score for item in restored.items} == pytest.approx(scores)


@pytest.mark.parametrize("delete_article", [False, True])
def test_pending_deletes_do_not_hide_committed_vectors(
    session: Session,
    delete_article: bool,
) -> None:
    seed(session, [1.0, 0.0])
    original = matrix(session).copy()
    model = Article if delete_article else EmbeddingRecord
    session.delete(session.scalars(select(model)).one())
    session.flush()
    assert index.get_index(session) is None
    with Session(session.get_bind()) as reader:
        np.testing.assert_array_equal(matrix(reader), original)
    session.rollback()
    np.testing.assert_array_equal(matrix(session), original)


def test_importing_cache_after_a_flush_keeps_pending_vectors_private(tmp_path: Path) -> None:
    # A fresh interpreter makes this a real late import, independent of pytest's
    # collection order and other modules that already imported the search service.
    script = textwrap.dedent("""
        import sys
        import numpy as np
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from newstrace.models import Base, Article, EmbeddingRecord

        engine = create_engine(sys.argv[1])
        Base.metadata.create_all(engine)
        with Session(engine) as writer:
            writer.add(Article(id=1, url='a', canonical_url='a', source_domain='a',
                               normalized_text_hash='a', normalized_title_hash='a'))
            writer.flush()
            record = EmbeddingRecord(article_id=1, model_name='test', method='full',
                dimension=2, fit_version='identity', cache_key='a',
                vector_blob=np.array([1., 0.], dtype=np.float32).tobytes())
            writer.add(record)
            writer.commit()
            record.vector_blob = np.array([0., 1.], dtype=np.float32).tobytes()
            writer.flush()
            assert 'newstrace.retrieval.index' not in sys.modules
            from newstrace.retrieval.index import get_index
            np.testing.assert_array_equal(get_index(writer).matrix, [[0., 1.]])
            with Session(engine) as reader:
                np.testing.assert_array_equal(get_index(reader).matrix, [[1., 0.]])
            writer.rollback()
            np.testing.assert_array_equal(get_index(writer).matrix, [[1., 0.]])
    """)
    result = subprocess.run(
        [sys.executable, "-c", script, f"sqlite:///{tmp_path / 'late-import.db'}"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
