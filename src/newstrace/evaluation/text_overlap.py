"""Exact normalized-text diagnostics for the selected clustering streams.

This audit does not infer paraphrases, source independence or label equivalence
across splits. Counts use groups, never a quadratic expansion of report pairs.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from newstrace.models import Article
from newstrace.utils import normalize_unicode, sha256_text

if TYPE_CHECKING:
    from newstrace.evaluation.cluster_bench import BenchDocument

NORMALIZATION = "nfkc-body-text-v1"
_IDS_PER_GROUP = 5


def _index(documents: Sequence[BenchDocument]) -> tuple[dict[str, list[BenchDocument]], int]:
    groups: dict[str, list[BenchDocument]] = defaultdict(list)
    blanks = 0
    for document in documents:
        # Use the same headline punctuation and body assembly as _embed.
        text = normalize_unicode(Article(title=document.title, excerpt=document.text).body_text)
        if not text:
            blanks += 1
        else:
            groups[sha256_text(text)].append(document)
    return dict(groups), blanks


def _pairs(size: int) -> int:
    return size * (size - 1) // 2


def _members(documents: Sequence[BenchDocument]) -> dict[str, Any]:
    # Samples are bounded in the artifact; all records contribute to totals.
    from heapq import nsmallest

    sample = nsmallest(_IDS_PER_GROUP, documents, key=lambda d: (d.doc_id, d.cluster))
    return {
        "documents": len(documents),
        "sample": [{"id": d.doc_id, "label": d.cluster} for d in sample],
        "omitted_documents": max(0, len(documents) - len(sample)),
    }


def _describe(groups: dict[str, list[BenchDocument]], blanks: int, limit: int) -> dict[str, Any]:
    duplicate_groups = 0
    duplicate_documents = 0
    duplicate_pairs = 0
    conflict_groups = 0
    conflict_pairs = 0
    details: list[dict[str, Any]] = []
    for digest, documents in sorted(groups.items()):
        size = len(documents)
        if size < 2:
            continue
        pairs = _pairs(size)
        labels = Counter(d.cluster for d in documents)
        conflicts = pairs - sum(_pairs(count) for count in labels.values())
        duplicate_groups += 1
        duplicate_documents += size
        duplicate_pairs += pairs
        conflict_groups += bool(conflicts)
        conflict_pairs += conflicts
        if len(details) < limit:
            detail = {"sha256": digest, **_members(documents), "label_conflict_pairs": conflicts}
            if conflicts:
                first = min(documents, key=lambda d: (d.doc_id, d.cluster))
                second = min(
                    (d for d in documents if d.cluster != first.cluster),
                    key=lambda d: (d.doc_id, d.cluster),
                )
                detail["label_conflict_example"] = [
                    {"id": d.doc_id, "label": d.cluster} for d in (first, second)
                ]
            details.append(detail)
    return {
        "documents": sum(map(len, groups.values())) + blanks,
        "blank_documents": blanks,
        "distinct_nonblank_texts": len(groups),
        "duplicate_groups": duplicate_groups,
        "duplicate_documents": duplicate_documents,
        "duplicate_pairs": duplicate_pairs,
        "label_conflict_groups": conflict_groups,
        "label_conflict_pairs": conflict_pairs,
        "groups": details,
        "omitted_groups": duplicate_groups - len(details),
    }


def audit_text_overlap(
    test: Sequence[BenchDocument],
    dev: Sequence[BenchDocument] | None = None,
    *,
    max_groups: int = 10,
) -> dict[str, Any]:
    """Audit selected streams, preserving case/punctuation and excluding blanks.

    ``dev=None`` means cross-split overlap was not assessed. An empty dev stream
    was assessed and has no overlap. Gold labels are interpreted within each
    split only. SHA-256 digests identify NFKC/control/whitespace-normalized
    Article.body_text, not model tokens, truncated input or semantic matches.
    """
    if type(max_groups) is not int or not 0 <= max_groups <= 100:
        raise ValueError("max_groups must be an integer between 0 and 100")
    test_groups, test_blanks = _index(test)
    dev_groups, dev_blanks = _index(dev or [])
    shared = sorted(test_groups.keys() & dev_groups.keys())
    overlap = {
        "status": "not_assessed" if dev is None else "overlap" if shared else "disjoint",
        "groups": len(shared),
        "dev_documents": sum(len(dev_groups[key]) for key in shared),
        "test_documents": sum(len(test_groups[key]) for key in shared),
        "pairs": sum(len(dev_groups[key]) * len(test_groups[key]) for key in shared),
        "examples": [
            {"sha256": key, "dev": _members(dev_groups[key]), "test": _members(test_groups[key])}
            for key in shared[:max_groups]
        ],
        "omitted_groups": max(0, len(shared) - max_groups),
    }
    return {
        "schema_version": 1,
        "normalization": NORMALIZATION,
        "scope": "selected language and chronological prefix; no rows removed",
        "max_groups": max_groups,
        "max_sample_documents_per_split_group": _IDS_PER_GROUP,
        "test": _describe(test_groups, test_blanks, max_groups),
        "dev": _describe(dev_groups, dev_blanks, max_groups) if dev is not None else None,
        "cross_split": overlap,
    }


def render_text_overlap(audit: dict[str, Any]) -> str:
    """Compact human-readable counts; detailed ID samples remain in JSON."""
    cross = audit["cross_split"]
    lines = [
        "Text overlap audit (selected streams; normalized exact text only):",
        f"Dev/test: {cross['status']}; {cross['groups']} shared text groups, "
        f"{cross['dev_documents']} dev / {cross['test_documents']} test documents, "
        f"{cross['pairs']} cross-split pairs.",
    ]
    for name in ("dev", "test"):
        split = audit[name]
        if split is not None:
            lines.append(
                f"{name}: {split['duplicate_groups']} repeated text groups, "
                f"{split['duplicate_documents']} documents, {split['label_conflict_pairs']} "
                f"different-label pairs; {split['blank_documents']} blank documents excluded."
            )
    lines.append(
        "Overlap is a leakage review signal, not a measured quality effect. "
        "Labels are compared within each split only; no records are removed. "
        "Near-duplicates, tokenizer truncation and semantic leakage are not assessed."
    )
    return "\n".join(lines)
