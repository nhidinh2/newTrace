"""Build a bounded, reproducible queue of article pairs for human review."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from rich.console import Console
from sqlalchemy.exc import SQLAlchemyError

from newstrace.config import REPO_ROOT, get_settings
from newstrace.db import session_scope
from newstrace.evaluation.label_queue import build_label_queue, validate_options
from newstrace.utils import truncate

console = Console()
FIELDS = [
    "article_a_id",
    "article_b_id",
    "score",
    "hours_apart",
    "domain_a",
    "domain_b",
    "title_a",
    "title_b",
    "url_a",
    "url_b",
    "same_story",
    "reviewer",
    "notes",
    "cosine",
    "title_overlap",
    "entity_overlap",
    "gap_days",
    "threshold",
    "distance",
]


def _csv_text(value: str) -> str:
    # Preserve text as data when a reviewer opens the file in a spreadsheet.
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build a story-pair labelling queue.")
    parser.add_argument("--limit", type=int, default=60, help="Maximum pairs to retain")
    parser.add_argument("--band", type=float, default=0.12, help="Half-width around the threshold")
    parser.add_argument("--model", default=None, help="Stored full embedding model (no downloads)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    try:
        validate_options(args.limit, args.band)
    except ValueError as exc:
        parser.error(str(exc))
    output = Path(args.output) if args.output else REPO_ROOT / "data/labels/story_pairs.queue.csv"
    try:
        audit_path = output.with_suffix(output.suffix + ".audit.json")
        with session_scope() as session:
            queue = build_label_queue(
                session,
                settings=get_settings(),
                limit=args.limit,
                band=args.band,
                model_name=args.model,
            )
            rows = []
            for pair in queue.pairs:
                a, b = queue.articles[pair.article_a_id], queue.articles[pair.article_b_id]
                rows.append(
                    {
                        "article_a_id": a.id,
                        "article_b_id": b.id,
                        "score": round(pair.score, 6),
                        "hours_apart": round(pair.gap_days * 24, 6),
                        "domain_a": _csv_text(a.source_domain),
                        "domain_b": _csv_text(b.source_domain),
                        "title_a": _csv_text(truncate(a.title, 140)),
                        "title_b": _csv_text(truncate(b.title, 140)),
                        "url_a": _csv_text(a.url),
                        "url_b": _csv_text(b.url),
                        "same_story": "",
                        "reviewer": "",
                        "notes": "",
                        "cosine": pair.cosine,
                        "title_overlap": pair.title_overlap,
                        "entity_overlap": pair.entity_overlap,
                        "gap_days": pair.gap_days,
                        "threshold": queue.audit["threshold"],
                        "distance": pair.distance,
                    }
                )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        audit_path.write_text(json.dumps(queue.audit, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, SQLAlchemyError) as exc:
        console.print(f"Label queue failed: {exc}", markup=False)
        return 1
    console.print(f"Wrote {len(rows)} review pairs to {output}", markup=False)
    console.print(f"Scoring audit: {audit_path}", markup=False)
    console.print(
        f"Scored {queue.audit['pairs_scored']} eligible pairs; "
        f"{queue.audit['pairs_in_band']} in band. Excluded "
        f"{queue.audit['missing_embeddings']} originals without selected embeddings and "
        f"{queue.audit['undated_embedded_articles']} undated embedded originals."
    )
    console.print(
        "Scores use one-article story proxies, not full clustering replay. "
        "Fill in same_story (1/0), reviewer and notes; save separately as story_pairs.csv. "
        "Boundary samples cannot estimate corpus-wide accuracy."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
