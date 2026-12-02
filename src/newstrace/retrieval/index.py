"""Process-level cache of materialised retrieval indexes.

Building an index means reading one ``LargeBinary`` per article, stacking the
blobs into a matrix and normalising it.  On a six-thousand article corpus that
is roughly 230 ms -- against a 6 ms search -- so doing it per request made the
serving path forty times slower than the retrieval it was serving.

The cache holds one :class:`~newstrace.retrieval.exact.DenseRetriever` per
``(method, dimension, fit_version)`` and keeps it current in two ways:

* a *signature* -- the row count and the highest ``embedding_records`` primary
  key for that representation -- is re-read before every use.  It is one
  aggregate query (sub-millisecond, index-only) and it catches the ordinary
  case of another process ingesting articles while the UI is open.  When only
  new rows appeared, the cached matrix is *extended* with those rows rather
  than rebuilt.
* :func:`invalidate` is called by the writers, because a vector rewritten in
  place (re-running a sweep under an existing ``fit_version``) changes neither
  the count nor the maximum id.

Both are needed: the signature covers other processes, the explicit call
covers this one. Keys use bind object identity, not its URL. ORM vector writes
use transaction-private entries; commit, rollback, savepoint completion and
session close discard them. Committed append-only growth still extends shared
indexes. Rewrites/deletes also invalidate shared entries at transaction end.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import Connection, Engine, event, func, select
from sqlalchemy.orm import Session, SessionTransaction

from newstrace.config import Settings, get_settings
from newstrace.logging import get_logger
from newstrace.models import Article, EmbeddingRecord, ProjectionArtifact
from newstrace.representations.embedder import from_blob
from newstrace.representations.projection import load_projector
from newstrace.representations.registry import latest_fit_version
from newstrace.retrieval.exact import DenseRetriever

logger = get_logger(__name__)

# The database is part of the key: one process can rebind the engine (tests
# do, and so does anything pointed at a second corpus), and a matrix from the
# previous database would otherwise be served for the new one.
IndexKey = tuple[Engine | Connection, str, int | None, str | None, SessionTransaction | None]
_WRITES = "newstrace_retrieval_cache_writes"
_OBSERVED = "newstrace_retrieval_cache_transaction"


def _bind_key(session: Session) -> Engine | Connection:
    # Equal URLs can name independent in-memory databases, or a replaced file.
    # Connection-bound sessions may be inside an externally managed transaction.
    return session.get_bind(mapper=EmbeddingRecord)


@dataclass
class _Entry:
    retriever: DenseRetriever
    count: int
    max_record_id: int
    dimension: int
    fit_version: str


_CACHE: OrderedDict[IndexKey, _Entry] = OrderedDict()
_LOCK = threading.RLock()
_STATS = {"hits": 0, "misses": 0, "extends": 0}


def _evict_transaction(transaction: SessionTransaction | None) -> None:
    for key in [key for key in _CACHE if key[4] is transaction and transaction is not None]:
        del _CACHE[key]


def _evict_shared(bind: Engine | Connection) -> None:
    engine = bind.engine if isinstance(bind, Connection) else bind
    for key in [key for key in _CACHE if key[0] is engine and key[4] is None]:
        del _CACHE[key]


@event.listens_for(Session, "after_transaction_create")
def _transaction_started(session: Session, transaction: SessionTransaction) -> None:
    if transaction.parent is None:
        session.info[_OBSERVED] = transaction


@event.listens_for(Session, "after_flush")
def _track_vector_writes(session: Session, flush_context: Any) -> None:
    """Keep ORM writes private until the enclosing transaction ends.

    Appends leave shared entries intact: their signatures will detect the new
    rows after commit. Rewrites, deletes and artifact changes need eviction both
    now and at transaction end (another reader can cache old committed rows).
    """
    changed = [
        obj
        for obj in session.new | session.dirty | session.deleted
        if isinstance(obj, (EmbeddingRecord, ProjectionArtifact))
        or (isinstance(obj, Article) and obj in session.deleted)
    ]
    if not changed:
        return
    with _LOCK:
        writes = session.info.setdefault(_WRITES, {})
        for obj in changed:
            bind = session.get_bind(mapper=type(obj))
            destructive = not isinstance(obj, EmbeddingRecord) or obj not in session.new
            writes[bind] = writes.get(bind, False) or destructive
            if destructive:
                _evict_shared(bind)
        _evict_transaction(session.get_transaction())


@event.listens_for(Session, "after_transaction_end")
def _transaction_ended(session: Session, transaction: SessionTransaction) -> None:
    with _LOCK:
        if transaction.parent is None:
            _evict_transaction(transaction)
            session.info.pop(_OBSERVED, None)
            for bind, destructive in session.info.pop(_WRITES, {}).items():
                if destructive:
                    _evict_shared(bind)
        elif transaction.nested:
            # A savepoint may have rolled back a matrix already read by its root.
            _evict_transaction(session.get_transaction())


def _filtered(stmt: Any, method: str, dimension: int | None, fit_version: str | None) -> Any:
    stmt = stmt.where(EmbeddingRecord.method == method)
    if dimension is not None:
        stmt = stmt.where(EmbeddingRecord.dimension == dimension)
    if fit_version is not None:
        stmt = stmt.where(EmbeddingRecord.fit_version == fit_version)
    return stmt


def _signature(
    session: Session, method: str, dimension: int | None, fit_version: str | None
) -> tuple[int, int]:
    stmt = _filtered(
        select(func.count(EmbeddingRecord.id), func.max(EmbeddingRecord.id)),
        method,
        dimension,
        fit_version,
    )
    count, max_id = session.execute(stmt).one()
    return int(count or 0), int(max_id or 0)


def _load_rows(
    session: Session,
    method: str,
    dimension: int | None,
    fit_version: str | None,
    *,
    after_record_id: int = 0,
) -> tuple[list[int], list[Any], int, str]:
    stmt = _filtered(select(EmbeddingRecord), method, dimension, fit_version)
    if after_record_id:
        stmt = stmt.where(EmbeddingRecord.id > after_record_id)
    records = list(session.execute(stmt.order_by(EmbeddingRecord.id)).scalars())
    if not records:
        return [], [], dimension or 0, fit_version or ""
    ids = [int(r.article_id) for r in records]
    vectors = [from_blob(r.vector_blob, r.dimension) for r in records]
    return ids, vectors, int(records[0].dimension), str(records[0].fit_version)


def _projector_for(session: Session, method: str, fit_version: str) -> Any:
    """Load the saved projector for a stored representation, if there is one."""
    if method in ("full", "tfidf"):
        return None
    artifact = session.execute(
        select(ProjectionArtifact).where(ProjectionArtifact.fit_version == fit_version)
    ).scalar_one_or_none()
    if artifact is None:
        logger.warning(
            "No saved projector for fit_version=%s; queries may be mis-scaled", fit_version
        )
        return None
    path = Path(artifact.path)
    if not path.exists():
        logger.warning("Projector artifact missing on disk: %s", path)
        return None
    return load_projector(path)


def get_index(
    session: Session,
    *,
    method: str = "full",
    dimension: int | None = None,
    fit_version: str | None = None,
    settings: Settings | None = None,
) -> DenseRetriever | None:
    """Return a ready-to-search index, building or extending it only if needed.

    ``None`` means the representation has no stored vectors at all.
    """
    settings = settings or get_settings()
    if fit_version is None:
        # Resolve before keying: two fits of the same (method, dimension) are
        # two coordinate systems, and an index must hold exactly one.
        fit_version = latest_fit_version(session, method=method, dimension=dimension)
    with _LOCK:
        count, max_id = _signature(session, method, dimension, fit_version)
        # The signature query can autoflush writes; resolve their scope after it.
        bind = _bind_key(session)
        if session.info.get(_OBSERVED) is not session.get_transaction():
            # This transaction predates importing the cache; earlier flushes
            # could have escaped our listeners, so never publish its matrix.
            session.info.setdefault(_WRITES, {})[bind] = True
        private = bind in session.info.get(_WRITES, {}) or isinstance(bind, Connection)
        scope = session.get_transaction() if private else None
        key: IndexKey = (bind, method, dimension, fit_version, scope)
        if count == 0:
            _CACHE.pop(key, None)
            return None

        entry = _CACHE.get(key)
        if entry is not None and (count, max_id) == (entry.count, entry.max_record_id):
            _STATS["hits"] += 1
            _CACHE.move_to_end(key)
            return entry.retriever

        # Rows were only appended: grow the matrix instead of rebuilding it.
        if entry is not None and max_id > entry.max_record_id and count > entry.count:
            ids, vectors, _, _ = _load_rows(
                session, method, dimension, fit_version, after_record_id=entry.max_record_id
            )
            if len(ids) == count - entry.count:
                entry.retriever.extend(ids, np.vstack(vectors).astype(np.float32))
                entry.count, entry.max_record_id = count, max_id
                _STATS["extends"] += 1
                _CACHE.move_to_end(key)
                return entry.retriever

        ids, vectors, dim, resolved_fit = _load_rows(session, method, dimension, fit_version)
        if not ids:
            _CACHE.pop(key, None)
            return None

        matrix = np.vstack(vectors).astype(np.float32)
        retriever = DenseRetriever(
            ids,
            matrix,
            method=method,
            projector=_projector_for(session, method, resolved_fit),
        )
        _CACHE[key] = _Entry(retriever, count, max_id, dim, resolved_fit)
        _CACHE.move_to_end(key)
        _STATS["misses"] += 1
        while len(_CACHE) > max(1, settings.retrieval_cache_entries):
            evicted, _ = _CACHE.popitem(last=False)
            logger.debug("Evicted cached index %s", evicted)
        logger.info(
            "Built %s index: %s vectors, %s-d, %.1f MiB",
            method,
            len(ids),
            dim,
            retriever.memory_bytes() / (1024 * 1024),
        )
        return retriever


def invalidate(method: str | None = None, *, session: Session | None = None) -> None:
    """Drop indexes; pass the writing session for bulk SQL/external writers.

    ORM writes are tracked automatically. A session marks the current writes as
    private even when bulk SQL bypasses the ORM flush events.
    """
    with _LOCK:
        if session is not None:
            bind = _bind_key(session)
            session.info.setdefault(_WRITES, {})[bind] = True
        if method is None:
            _CACHE.clear()
            return
        for key in [k for k in _CACHE if k[1] == method]:
            del _CACHE[key]


def cache_stats() -> dict[str, int]:
    """Hit/miss/extend counters, exposed on the health endpoint."""
    with _LOCK:
        return {**_STATS, "entries": len(_CACHE)}


def describe() -> list[dict[str, Any]]:
    """One row per resident index (method, dimension, vectors, memory)."""
    with _LOCK:
        return [
            {
                "method": key[1],
                "dimension": entry.dimension,
                "fit_version": entry.fit_version,
                "vectors": len(entry.retriever.article_ids),
                "memory_mib": round(entry.retriever.memory_bytes() / (1024 * 1024), 3),
            }
            for key, entry in _CACHE.items()
        ]
