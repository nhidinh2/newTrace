"""Audit selected clustering splits for exact normalized text overlap, offline.

No encoder, model download, database or benchmark scoring is initialized.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from newstrace.evaluation.cluster_bench import ClusterBenchConfig, load_split
from newstrace.evaluation.text_overlap import audit_text_overlap, render_text_overlap


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/cluster_bench")
    parser.add_argument("--language", default="eng")
    parser.add_argument(
        "--max-documents", type=int, default=None, help="Chronological prefix per split"
    )
    parser.add_argument("--max-groups", type=int, default=10, help="Details per category, 0–100")
    parser.add_argument("--output", type=Path, default=None, help="Write JSON diagnostics")
    parser.add_argument(
        "--fail-on-overlap", action="store_true", help="Exit 1 on cross-split overlap"
    )
    args = parser.parse_args(argv)
    if args.max_documents is not None and args.max_documents < 1:
        parser.error("--max-documents must be positive")
    if not 0 <= args.max_groups <= 100:
        parser.error("--max-groups must be between 0 and 100")
    config = ClusterBenchConfig(
        data_dir=args.data_dir, language=args.language, max_documents=args.max_documents
    )
    try:
        test = load_split(config, "test")
        dev = load_split(config, "dev")
        if not test or not dev:
            raise ValueError("both selected language streams must contain documents")
        audit = audit_text_overlap(test, dev, max_groups=args.max_groups)
        audit["selection"] = {"language": config.language, "max_documents": config.max_documents}
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"Text audit failed: {exc}\n")
    print(render_text_overlap(audit))
    return int(args.fail_on_overlap and audit["cross_split"]["groups"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
