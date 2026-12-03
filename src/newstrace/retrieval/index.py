"""Process-level cache of materialised retrieval indexes.

Building an index means reading one ``LargeBinary`` per article, stacking the
blobs into a matrix and normalising it.  On a six-thousand article corpus that
is roughly 230 ms -- against a 6 ms search -- so doing it per request made the
serving path forty times slower than the retrieval it was serving.

The cache holds one :class:`~newstrace.retrieval.exact.DenseRetriever` per
``(method, dimension, fit_version, model, query_dimension)`` and keeps it current in two ways:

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
covers this one.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from newstrace.config import Settings, get_settings
from newstrace.logging import get_logger
from newstrace.models import EmbeddingRecord, ProjectionArtifact
from newstrace.representations.embedder import Embedder, from_blob
from newstrace.representations.projection import load_projector
from newstrace.representations.registry import latest_fit_version
from newstrace.retrieval.exact import DenseRetriever

logger = get_logger(__name__)

# The database is part of the key: one process can rebind the engine (tests
# do, and so does anything pointed at a second corpus), and a matrix from the
# previous database would otherwise be served for the new one.
IndexKey = tuple[str, str, int | None, str | None, str | None, int | None]


def _bind_key(session: Session) -> str:
    bind = session.get_bind()
    return str(getattr(bind, "url", bind))


@dataclass
class _Entry:
    retriever: DenseRetriever
    count: int
    max_record_id: int
    dimension: int
    fit_version: str


_CACHE: OrderedDict[IndexKey, _Entry] = OrderedDict()
_LOCK = threading.Lock()
_STATS = {"hits": 0, "misses": 0, "extends": 0}


def _filtered(
    stmt: Any,
    method: str,
    dimension: int | None,
    fit_version: str | None,
    model_name: str | None = None,
) -> Any:
    stmt = stmt.where(EmbeddingRecord.method == method)
    if dimension is not None:
        stmt = stmt.where(EmbeddingRecord.dimension == dimension)
    if fit_version is not None:
        stmt = stmt.where(EmbeddingRecord.fit_version == fit_version)
    if model_name is not None:
        stmt = stmt.where(EmbeddingRecord.model_name == model_name)
    return stmt


def _signature(
    session: Session,
    method: str,
    dimension: int | None,
    fit_version: str | None,
    model_name: str | None = None,
) -> tuple[int, int]:
    stmt = _filtered(
        select(func.count(EmbeddingRecord.id), func.max(EmbeddingRecord.id)),
        method,
        dimension,
        fit_version,
        model_name,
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
    model_name: str | None = None,
) -> tuple[list[int], list[Any], int, str]:
    stmt = _filtered(select(EmbeddingRecord), method, dimension, fit_version, model_name)
    if after_record_id:
        stmt = stmt.where(EmbeddingRecord.id > after_record_id)
    records = list(session.execute(stmt.order_by(EmbeddingRecord.id)).scalars())
    if not records:
        return [], [], dimension or 0, fit_version or ""
    ids = [int(r.article_id) for r in records]
    vectors = [from_blob(r.vector_blob, r.dimension) for r in records]
    return ids, vectors, int(records[0].dimension), str(records[0].fit_version)


def _projector_for(
    session: Session,
    method: str,
    fit_version: str,
    *,
    embedder: Embedder | None = None,
    dimension: int | None = None,
) -> Any:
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
    if embedder is not None and (
        artifact.source_model != embedder.name
        or artifact.method != method
        or artifact.dimension != dimension
    ):
        logger.warning("Incompatible projector metadata for fit_version=%s", fit_version)
        return None
    path = Path(artifact.path)
    if not path.exists():
        logger.warning("Projector artifact missing on disk: %s", path)
        return None
    projector = load_projector(path)
    if embedder is not None and (
        projector.method != method
        or projector.dimension != dimension
        or getattr(getattr(projector, "model", None), "n_features_in_", None) != embedder.dimension
    ):
        logger.warning("Incompatible projector geometry for fit_version=%s", fit_version)
        return None
    return projector


def get_index(
    session: Session,
    *,
    method: str = "full",
    dimension: int | None = None,
    fit_version: str | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
) -> DenseRetriever | None:
    """Return a ready-to-search index, building or extending it only if needed.

    Passing the serving embedder scopes fit selection, signatures, rows and
    cache entries to its model. Full vectors must also match its input width;
    compressed vectors require a compatible saved query projector. ``None``
    means no compatible representation is available. Omitting the embedder
    retains the unscoped interface for callers supplying their own vectors.
    """
    settings = settings or get_settings()
    model_name = embedder.name if embedder is not None else None
    if method == "full" and embedder is not None:
        if dimension is not None and dimension != embedder.dimension:
            return None
        dimension = embedder.dimension
    if fit_version is None:
        # Resolve before keying: two fits of the same (method, dimension) are
        # two coordinate systems, and an index must hold exactly one.
        fit_version = latest_fit_version(
            session, method=method, dimension=dimension, model_name=model_name
        )
    key: IndexKey = (
        _bind_key(session),
        method,
        dimension,
        fit_version,
        model_name,
        embedder.dimension if embedder is not None else None,
    )

    with _LOCK:
        count, max_id = _signature(session, method, dimension, fit_version, model_name)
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
                session,
                method,
                dimension,
                fit_version,
                after_record_id=entry.max_record_id,
                model_name=model_name,
            )
            if len(ids) == count - entry.count:
                entry.retriever.extend(ids, np.vstack(vectors).astype(np.float32))
                entry.count, entry.max_record_id = count, max_id
                _STATS["extends"] += 1
                _CACHE.move_to_end(key)
                return entry.retriever

        ids, vectors, dim, resolved_fit = _load_rows(
            session, method, dimension, fit_version, model_name=model_name
        )
        if not ids:
            _CACHE.pop(key, None)
            return None

        projector = _projector_for(
            session,
            method,
            resolved_fit,
            embedder=embedder,
            dimension=dim,
        )
        if embedder is not None and method != "full" and projector is None:
            return None
        matrix = np.vstack(vectors).astype(np.float32)
        retriever = DenseRetriever(
            ids,
            matrix,
            method=method,
            projector=projector,
            embedder=embedder,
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


def invalidate(method: str | None = None) -> None:
    """Drop cached indexes after vectors are written in place."""
    with _LOCK:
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
                "model_name": key[4],
                "dimension": entry.dimension,
                "fit_version": entry.fit_version,
                "vectors": len(entry.retriever.article_ids),
                "memory_mib": round(entry.retriever.memory_bytes() / (1024 * 1024), 3),
            }
            for key, entry in _CACHE.items()
        ]
