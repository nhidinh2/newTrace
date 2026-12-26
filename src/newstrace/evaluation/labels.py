"""Loading human/synthetic labels used by the evaluation suite.

Real labels are the project owner's job; NewsTrace ships only templates plus a
synthetic label file for the committed fixtures.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from newstrace.config import REPO_ROOT
from newstrace.models import Article

STORY_PAIRS_TEMPLATE = "story_pairs.template.csv"
STORY_LABELS_FILE = "fixture_story_labels.csv"
RETRIEVAL_TEMPLATE = "retrieval_judgments.template.csv"
LABELS_DIR = REPO_ROOT / "data" / "labels"


def load_story_labels(articles: Sequence[Article], path: Path | None = None) -> dict[int, int]:
    """Map ``article_id -> ground-truth story label`` via canonical URL."""
    target = path or (LABELS_DIR / STORY_LABELS_FILE)
    if not target.exists():
        return {}
    by_url = {a.canonical_url: a.id for a in articles}
    labels: dict[int, int] = {}
    label_ids: dict[str, int] = {}
    with target.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            url = (row.get("canonical_url") or "").strip()
            label = (row.get("story_label") or "").strip()
            if not url or not label or url not in by_url:
                continue
            labels[by_url[url]] = label_ids.setdefault(label, len(label_ids) + 1)
    return labels


def load_story_pairs(path: Path | None = None) -> list[tuple[int, int, int]]:
    """Load reviewed ``(article_a_id, article_b_id, same_story)`` triples."""
    target = path or (LABELS_DIR / "story_pairs.csv")
    if not target.exists():
        return []
    rows: list[tuple[int, int, int]] = []
    with target.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                a = int(row["article_a_id"])
                b = int(row["article_b_id"])
                same = int(row["same_story"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((a, b, same))
    return rows


def read_retrieval_judgments(
    path: Path | None = None,
) -> tuple[dict[str, dict[int, float]], dict[str, Any] | None]:
    """Validate a complete reviewer file; absence alone permits label fallback.

    Read once so the fingerprint identifies the exact bytes parsed. Query text is
    stripped as in generated queries; duplicate pairs after stripping are errors.
    """
    target = path or (LABELS_DIR / "retrieval_judgments.csv")
    try:
        raw = target.read_bytes()
    except FileNotFoundError:
        return {}, None
    try:
        text = raw.decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
        fields = reader.fieldnames
        required = {"query", "article_id", "relevance"}
        if not fields or len(fields) != len(set(fields)) or not required <= set(fields):
            raise ValueError("unique query, article_id and relevance columns are required")
        out: dict[str, dict[int, float]] = {}
        seen: set[tuple[str, int]] = set()
        rows = positive = 0
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"line {line}: wrong number of CSV fields")
            query = (row.get("query") or "").strip()
            try:
                article_id = int(row["article_id"])
                relevance = float(row["relevance"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {line}: invalid article_id or relevance") from exc
            if not query or article_id <= 0 or not math.isfinite(relevance) or relevance < 0:
                raise ValueError(
                    f"line {line}: require query, positive ID and finite nonnegative relevance"
                )
            pair = (query, article_id)
            if pair in seen:
                raise ValueError(f"line {line}: duplicate query/article pair")
            seen.add(pair)
            out.setdefault(query, {})[article_id] = relevance
            rows += 1
            positive += relevance > 0
        if not positive:
            raise ValueError(
                "reviewer file contains no positive judgments; no label fallback allowed"
            )
    except (UnicodeError, csv.Error, ValueError) as exc:
        raise ValueError(f"Invalid retrieval judgments: {exc}") from exc
    return out, {
        "schema_version": 1,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": rows,
        "queries": len(out),
        "positive_rows": positive,
        "zero_relevance_rows": rows - positive,
        "relevance_policy": "binary: relevance > 0; zero is nonrelevant",
    }


def load_retrieval_judgments(path: Path | None = None) -> dict[str, dict[int, float]]:
    """Load validated positive judgments, preserving the public loader contract."""
    judgments, _ = read_retrieval_judgments(path)
    return {
        query: positive
        for query, rows in judgments.items()
        if (positive := {aid: grade for aid, grade in rows.items() if grade > 0})
    }
