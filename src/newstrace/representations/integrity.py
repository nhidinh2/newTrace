"""Read-only full-vector diagnostics shared by the cache writer and CLI."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from newstrace.config import Settings, get_settings
from newstrace.models import Article, EmbeddingRecord
from newstrace.representations.embedder import Embedder, cache_key, get_embedder


def embedding_problems(
    blob: bytes | None, dimension: int, stored_key: str, expected_key: str
) -> tuple[list[str], bool]:
    """Check normalized-text identity and inline float32 values; zero is valid."""
    problems: list[str] = []
    if stored_key != expected_key:
        problems.append("stale_cache_key")
    if blob is None or not blob:
        problems.append("missing_blob")
    elif len(blob) != dimension * np.dtype(np.float32).itemsize:
        problems.append("invalid_blob_size")
    else:
        vector = np.frombuffer(blob, dtype=np.float32)
        if not np.isfinite(vector).all():
            problems.append("nonfinite_vector")
        else:
            return problems, bool(not np.any(vector))
    return problems, False


class EmbeddingIntegrityError(ValueError):
    """An existing cache row cannot safely be reused; no implicit repair occurs."""

    def __init__(self, record_id: int, article_id: int, problems: list[str]) -> None:
        self.record_id = record_id
        self.article_id = article_id
        self.problems = problems
        super().__init__(
            f"Full embedding record {record_id} for article {article_id} failed integrity "
            f"checks: {', '.join(problems)}. Run `newstrace audit-embeddings` to inspect "
            "the identity cache; existing vectors are not automatically rewritten."
        )


@dataclass
class EmbeddingIssue:
    record_id: int
    article_id: int
    problems: list[str]


@dataclass
class EmbeddingIntegrityAudit:
    model_name: str
    dimension: int
    preprocessing_version: str
    fit_version: str
    upper_record_id: int
    checked_records: int = 0
    invalid_records: int = 0
    zero_vectors: int = 0
    problem_counts: dict[str, int] = field(default_factory=dict)
    issues: list[EmbeddingIssue] = field(default_factory=list)
    omitted_issues: int = 0


def audit_embeddings(
    session: Session,
    *,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    batch_size: int = 200,
    max_issues: int = 25,
) -> EmbeddingIntegrityAudit:
    """Scan the active encoder's identity cache with bounded rows and details.

    Other fits/models/dimensions are excluded, as in ``ensure_embeddings``.
    Missing article coverage is not checked. No encode, index load or writes.
    A fixed upper ID excludes later inserts; concurrent edits are live reads.
    """
    from newstrace.representations.registry import FULL_FIT_VERSION

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or not 1 <= batch_size <= 400
    ):
        raise ValueError("batch_size must be an integer between 1 and 400")
    if (
        isinstance(max_issues, bool)
        or not isinstance(max_issues, int)
        or not 0 <= max_issues <= 100
    ):
        raise ValueError("max_issues must be an integer between 0 and 100")
    settings = settings or get_settings()
    embedder = embedder or get_embedder(settings)
    filters = (
        EmbeddingRecord.method == "full",
        EmbeddingRecord.model_name == embedder.name,
        EmbeddingRecord.dimension == embedder.dimension,
        EmbeddingRecord.fit_version == FULL_FIT_VERSION,
    )
    # Suppress autoflush so a read-only audit never writes caller-owned changes.
    with session.no_autoflush:
        upper_id = int(session.scalar(select(func.max(EmbeddingRecord.id)).where(*filters)) or 0)
        report = EmbeddingIntegrityAudit(
            model_name=embedder.name,
            dimension=embedder.dimension,
            preprocessing_version=settings.preprocessing_version,
            fit_version=FULL_FIT_VERSION,
            upper_record_id=upper_id,
        )
        counts: Counter[str] = Counter()
        after_id = 0
        while after_id < upper_id:
            # Scalar rows avoid growing the session's ORM identity map or
            # retaining every decoded vector/text in Python.
            rows = session.execute(
                select(
                    EmbeddingRecord.id,
                    EmbeddingRecord.article_id,
                    EmbeddingRecord.cache_key,
                    EmbeddingRecord.vector_blob,
                    Article.title,
                    Article.excerpt,
                    Article.description,
                )
                .join(Article, Article.id == EmbeddingRecord.article_id)
                .where(*filters, EmbeddingRecord.id > after_id, EmbeddingRecord.id <= upper_id)
                .order_by(EmbeddingRecord.id)
                .limit(batch_size)
            ).all()
            if not rows:
                break
            for record_id, article_id, stored_key, blob, title, excerpt, description in rows:
                # Use the same body construction as the embedding writer.
                text = Article(title=title, excerpt=excerpt, description=description).body_text
                problems, zero = embedding_problems(
                    blob,
                    embedder.dimension,
                    stored_key,
                    cache_key(text, embedder.name, settings.preprocessing_version),
                )
                report.checked_records += 1
                report.zero_vectors += int(zero)
                if problems:
                    report.invalid_records += 1
                    counts.update(problems)
                    if len(report.issues) < max_issues:
                        report.issues.append(EmbeddingIssue(record_id, article_id, problems))
            after_id = rows[-1].id
            # Drop this batch before fetching another; vector payload bytes
            # and text memory are bounded by one requested page.
            del rows
        report.problem_counts = dict(sorted(counts.items()))
        report.omitted_issues = report.invalid_records - len(report.issues)
        return report
