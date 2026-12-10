"""Missing-only backfill owns bounded transactions and preserves research state."""

import json

import numpy as np
import pytest
from sqlalchemy import delete, event, select
from sqlalchemy.orm import sessionmaker
from typer.testing import CliRunner

from newstrace.cli import app
from newstrace.config import get_settings
from newstrace.db import get_session_factory
from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.backfill import BackfillError, backfill_embeddings
from newstrace.representations.embedder import HashingEmbedder, cache_key, from_blob, to_blob


def test_backfill_cli_preview_contract(session):
    result = CliRunner().invoke(app, ["backfill-embeddings", "--dry-run"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["dry_run"] is True
    assert report["model_name"] == "hashing-ngram-v1-384"
    assert report["dimension"] == 384
    assert report["fit_version"] == "identity"
    assert report["scanned"] == report["written"] == 0
    assert report["complete"] is True


def reports(session, count):
    rows = [
        Article(
            url=f"https://example.test/{i}",
            canonical_url=f"https://example.test/{i}",
            title=f"Report number {i}",
            excerpt=f"A detailed report about development {i}.",
            source_domain="example.test",
            normalized_text_hash=f"t{i}",
            normalized_title_hash=f"h{i}",
            is_near_duplicate=(i == 0),
        )
        for i in range(count)
    ]
    session.add_all(rows)
    session.commit()
    return rows


def vector(
    session, article, model="hashing-ngram-v1-8", dim=8, fit="identity", blob=None, method="full"
):
    row = EmbeddingRecord(
        article_id=article.id,
        model_name=model,
        dimension=dim,
        fit_version=fit,
        method=method,
        cache_key="existing",
        vector_blob=blob,
    )
    session.add(row)
    session.commit()
    return row


def run(**kwargs):
    return backfill_embeddings(get_session_factory(), embedder=HashingEmbedder(8), **kwargs)


def stored(session):
    session.expire_all()
    return [
        (
            r.id,
            r.article_id,
            r.model_name,
            r.dimension,
            r.method,
            r.fit_version,
            r.cache_key,
            r.vector_blob,
            r.vector_path,
            r.created_at,
        )
        for r in session.scalars(select(EmbeddingRecord).order_by(EmbeddingRecord.id))
    ]


def test_backfill_is_scoped_append_only_and_idempotent(session):
    a = reports(session, 6)
    vector(session, a[0], fit="old")
    vector(session, a[1], model="foreign", fit="foreign")
    vector(session, a[2], dim=9, fit="wrong-width")
    vector(session, a[3], method="svd", fit="compressed")
    vector(session, a[4], fit="newest", blob=b"bad")
    # An existing null/damaged vector is preserved; newest fit is by row ID.
    vector(session, a[5], fit="newest")
    before = stored(session)
    result = run(batch_size=2)
    assert (
        result.fit_version,
        result.scanned,
        result.already_present,
        result.missing,
        result.written,
        result.batches,
        result.complete,
    ) == ("newest", 6, 2, 4, 4, 3, True)
    assert stored(session)[: len(before)] == before
    new_rows = list(
        session.scalars(select(EmbeddingRecord).where(EmbeddingRecord.id > before[-1][0]))
    )
    assert [r.article_id for r in new_rows] == [a[i].id for i in range(4)]
    for r in new_rows:
        article = session.get(Article, r.article_id)
        assert r.cache_key == cache_key(
            article.body_text, result.model_name, get_settings().preprocessing_version
        )
        np.testing.assert_array_equal(
            from_blob(r.vector_blob, 8), HashingEmbedder(8).encode([article.body_text])[0]
        )
    after = stored(session)
    rerun = run(batch_size=1)
    assert rerun.written == 0 and rerun.already_present == 6
    assert stored(session) == after


def test_preview_does_not_encode_or_write(session, monkeypatch):
    reports(session, 5)
    monkeypatch.setattr(HashingEmbedder, "encode", lambda *_: pytest.fail("preview encoded"))
    result = run(dry_run=True, max_articles=3, batch_size=2)
    assert (result.scanned, result.missing, result.written, result.last_article_id) == (3, 3, 0, 3)
    assert result.complete is False
    assert stored(session) == []


def test_limit_and_resume_with_frozen_upper_bound(session):
    a = reports(session, 5)
    first = run(max_articles=2, batch_size=1)
    assert first.last_article_id == 2 and first.through_id == 5 and not first.complete
    # A later arrival must wait for the next full run.
    session.add(
        Article(
            url="https://later.test/",
            canonical_url="https://later.test/",
            title="Later arrival",
            source_domain="later.test",
            normalized_text_hash="late",
            normalized_title_hash="late",
        )
    )
    session.commit()
    second = run(
        after_id=first.last_article_id,
        through_id=first.through_id,
        fit_version=first.fit_version,
        max_articles=3,
    )
    assert second.complete and second.written == 3 and second.last_article_id == a[-1].id
    assert run().written == 1


@pytest.mark.parametrize("max_articles", [None, 1, 2, 4])
def test_sparse_deleted_ids_and_exact_end_limits(session, max_articles):
    a = reports(session, 4)
    session.execute(delete(Article).where(Article.id.in_([a[1].id, a[3].id])))
    session.commit()
    result = run(batch_size=1, through_id=4, max_articles=max_articles)
    assert result.scanned == min(max_articles or 2, 2)
    assert result.complete is (max_articles != 1)


def test_failure_rolls_back_whole_batch_and_keeps_prior_checkpoint(session, monkeypatch):
    reports(session, 5)
    original = HashingEmbedder.encode
    calls = 0

    def fail_second(self, texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic failure")
        return original(self, texts)

    monkeypatch.setattr(HashingEmbedder, "encode", fail_second)
    with pytest.raises(BackfillError) as error:
        run(batch_size=2)
    result = error.value.result
    assert (result.scanned, result.written, result.batches, result.last_article_id) == (2, 2, 1, 2)
    assert [r[1] for r in stored(session)] == [1, 2]
    monkeypatch.setattr(HashingEmbedder, "encode", original)
    resumed = run(
        after_id=result.last_article_id,
        through_id=result.through_id,
        fit_version=result.fit_version,
    )
    assert resumed.written == 3 and resumed.complete


@pytest.mark.parametrize(
    "output",
    [
        np.zeros((1, 8)),
        np.zeros((2, 9)),
        np.zeros((2, 8, 1)),
        np.full((2, 8), np.nan),
        np.full((2, 8), np.inf),
    ],
)
def test_invalid_encoder_output_never_partially_writes(session, monkeypatch, output):
    reports(session, 2)
    monkeypatch.setattr(HashingEmbedder, "encode", lambda *_: output)
    with pytest.raises(BackfillError) as error:
        run()
    assert error.value.result.written == error.value.result.last_article_id == 0
    assert stored(session) == []


def test_blank_text_zero_vector_is_supported(session):
    a = reports(session, 1)[0]
    a.title = a.excerpt = ""
    session.commit()
    assert run().written == 1
    assert stored(session)[0][7] == to_blob(np.zeros(8, dtype=np.float32))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": 401},
        {"batch_size": 1.5},
        {"batch_size": True},
        {"max_articles": 0},
        {"max_articles": False},
        {"after_id": -1},
        {"through_id": 2**63},
        {"after_id": 5, "through_id": 4},
        {"fit_version": ""},
        {"fit_version": "x" * 65},
    ],
)
def test_invalid_controls_rejected_before_encoder_or_session(kwargs):
    def forbidden():
        pytest.fail("invalid controls accessed database")

    with pytest.raises(ValueError):
        backfill_embeddings(forbidden, **kwargs)


def test_fit_pin_must_match_actual_encoder(session):
    a = reports(session, 1)[0]
    vector(session, a, model="foreign", fit="elsewhere")
    with pytest.raises(ValueError, match="must already exist"):
        run(fit_version="elsewhere")


def test_newest_fit_is_frozen_across_batches(session):
    a = reports(session, 3)
    vector(session, a[0], fit="selected")
    factory = get_session_factory()
    opens = 0

    def new_session():
        nonlocal opens
        opens += 1
        if opens == 3:
            # A separate writer finishes between the first and second batches.
            with factory() as writer, writer.begin():
                writer.add(
                    EmbeddingRecord(
                        article_id=a[0].id,
                        model_name="hashing-ngram-v1-8",
                        dimension=8,
                        method="full",
                        fit_version="later",
                        cache_key="later",
                        vector_blob=to_blob(np.ones(8, dtype=np.float32)),
                    )
                )
        return factory()

    result = backfill_embeddings(new_session, embedder=HashingEmbedder(8), batch_size=1)
    assert result.fit_version == "selected"
    selected = [r for r in stored(session) if r[5] == "selected"]
    assert [r[1] for r in selected] == [a[0].id, a[1].id, a[2].id]
    assert len([r for r in stored(session) if r[5] == "later"]) == 1


def test_commit_failure_returns_previous_checkpoint(session):
    reports(session, 3)
    factory = sessionmaker(bind=session.get_bind())  # expire_on_commit=True too
    count = 0

    def fail_commit(db):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("synthetic commit failure")

    event.listen(factory, "before_commit", fail_commit)
    with pytest.raises(BackfillError) as error:
        backfill_embeddings(factory, embedder=HashingEmbedder(8), batch_size=1)
    assert error.value.result.written == error.value.result.last_article_id == 1
    assert len(stored(session)) == 1


def test_real_research_state_is_preserved(populated_session):
    session = populated_session
    tables = [
        table for table in Article.metadata.sorted_tables if table.name != "embedding_records"
    ]
    before = {t.name: list(session.execute(select(t)).all()) for t in tables}
    vectors_before = stored(session)
    result = run(batch_size=2)
    assert result.written == 4  # includes the detected copy; different encoder
    after = {t.name: list(session.execute(select(t)).all()) for t in tables}
    assert after == before
    assert stored(session)[: len(vectors_before)] == vectors_before


def test_cli_failure_emits_resume_checkpoint(session, monkeypatch):
    reports(session, 3)
    original = HashingEmbedder.encode
    calls = 0

    def encode(self, texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("sensitive provider text must not appear")
        return original(self, texts)

    monkeypatch.setattr(HashingEmbedder, "encode", encode)
    cli = CliRunner().invoke(app, ["backfill-embeddings", "--batch-size", "1"])
    assert cli.exit_code == 1
    report = json.loads(cli.stdout)
    assert report["written"] == report["last_article_id"] == 1
    assert report["through_id"] == 3 and "error" in report
    assert "sensitive" not in cli.output


@pytest.mark.parametrize(
    "args",
    [
        ["--batch-size", "0"],
        ["--max-articles", "0"],
        ["--after-id", "3", "--through-id", "2"],
        ["--fit-version", "unknown"],
    ],
)
def test_cli_bad_controls_are_usage_errors(session, args):
    result = CliRunner().invoke(app, ["backfill-embeddings", *args])
    assert result.exit_code == 2
    assert stored(session) == []


def test_large_corpus_bounds_queries_and_encoder_batches(session, monkeypatch):
    reports(session, 1201)
    original = HashingEmbedder.encode
    batch_lengths = []
    parameters = []
    loaded_per_session = {}
    factory = sessionmaker(bind=session.get_bind())

    def encode(self, texts):
        batch_lengths.append(len(texts))
        return original(self, texts)

    def loaded(db, instance):
        loaded_per_session[db] = loaded_per_session.get(db, 0) + 1

    def queried(conn, cursor, statement, params, context, many):
        if statement.lstrip().upper().startswith("SELECT"):
            parameters.append(len(params))

    monkeypatch.setattr(HashingEmbedder, "encode", encode)
    event.listen(factory, "loaded_as_persistent", loaded)
    event.listen(session.get_bind(), "before_cursor_execute", queried)
    try:
        result = backfill_embeddings(factory, embedder=HashingEmbedder(8), batch_size=400)
    finally:
        event.remove(session.get_bind(), "before_cursor_execute", queried)
    assert result.written == result.scanned == 1201
    assert result.batches == 4 and result.complete
    assert batch_lengths == [400, 400, 400, 1]
    assert max(loaded_per_session.values()) == 400
    assert max(parameters) <= 405  # 400 IDs plus representation predicates
    assert all(not db.identity_map for db in loaded_per_session)


def test_actual_auto_fallback_identity_is_reported(session, monkeypatch):
    from newstrace.config import Settings
    from newstrace.representations import embedder as module

    reports(session, 1)

    def unavailable(*args, **kwargs):
        raise ImportError("offline")

    monkeypatch.setattr(module, "SentenceTransformerEmbedder", unavailable)
    monkeypatch.setattr(module, "detect_device", lambda: "cpu")
    result = backfill_embeddings(
        get_session_factory(),
        settings=Settings(
            embedding_backend="auto",
            embedding_model="unavailable-transformer",
            embedding_dimension_fallback=8,
        ),
    )
    assert result.model_name == "hashing-ngram-v1-8" and result.dimension == 8
    assert stored(session)[0][2] == result.model_name


def test_encoder_identity_change_rolls_back(session):
    reports(session, 1)

    class ChangingEncoder(HashingEmbedder):
        def encode(self, texts):
            values = super().encode(texts)
            self.name = "changed"
            return values

    with pytest.raises(BackfillError):
        backfill_embeddings(get_session_factory(), embedder=ChangingEncoder(8))
    assert stored(session) == []


def test_successful_batches_work_with_expiring_sessions(session):
    reports(session, 3)
    result = backfill_embeddings(
        sessionmaker(bind=session.get_bind()), embedder=HashingEmbedder(8), batch_size=1
    )
    assert result.complete and result.written == result.last_article_id == 3


def test_successful_cli_write_is_repeatable(session):
    reports(session, 3)
    runner = CliRunner()
    first = runner.invoke(app, ["backfill-embeddings", "--max-articles", "2"])
    assert first.exit_code == 0, first.output
    report = json.loads(first.stdout)
    assert report["written"] == 2 and report["complete"] is False
    second = runner.invoke(
        app,
        [
            "backfill-embeddings",
            "--after-id",
            str(report["last_article_id"]),
            "--through-id",
            str(report["through_id"]),
            "--fit-version",
            report["fit_version"],
        ],
    )
    assert second.exit_code == 0, second.output
    assert json.loads(second.stdout)["written"] == 1
    third = runner.invoke(app, ["backfill-embeddings"])
    assert third.exit_code == 0
    assert json.loads(third.stdout)["written"] == 0


def test_warm_full_index_sees_backfilled_reports(session):
    from newstrace.retrieval.index import get_index, invalidate

    a = reports(session, 3)
    encoder = HashingEmbedder(8)
    vector(session, a[0], blob=to_blob(encoder.encode([a[0].body_text])[0]))
    invalidate()
    before = get_index(session, method="full", dimension=8, fit_version="identity")
    assert before.article_ids == [a[0].id]
    assert run().written == 2
    after = get_index(session, method="full", dimension=8, fit_version="identity")
    assert after is not before
    assert after.article_ids == [a[0].id, a[1].id, a[2].id]
    query = encoder.encode([a[1].body_text])[0]
    hits = after.search(query, k=3)
    assert {h.article_id for h in hits} == {r.id for r in a}


def test_unique_constraint_failure_rolls_back_batch(session):
    from sqlalchemy.exc import IntegrityError

    reports(session, 4)
    factory = sessionmaker(bind=session.get_bind())
    flushes = 0

    def conflict(db, context, instances):
        nonlocal flushes
        flushes += 1
        if flushes == 2:
            row = next(r for r in db.new if isinstance(r, EmbeddingRecord))
            db.add(
                EmbeddingRecord(
                    article_id=row.article_id,
                    model_name=row.model_name,
                    dimension=row.dimension,
                    method=row.method,
                    fit_version=row.fit_version,
                    cache_key="conflict",
                    vector_blob=row.vector_blob,
                )
            )

    event.listen(factory, "before_flush", conflict)
    with pytest.raises(BackfillError) as error:
        backfill_embeddings(factory, embedder=HashingEmbedder(8), batch_size=2)
    assert isinstance(error.value.__cause__, IntegrityError)
    assert error.value.result.written == error.value.result.last_article_id == 2
    assert [r[1] for r in stored(session)] == [1, 2]
