"""Compare sparse TF-IDF query scoring with the former dense-result path.

Synthetic query-only microbenchmark: both paths share one fitted vocabulary and
weights. This does not measure live API latency, fit cost or retrieval quality.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import scipy
import sklearn

from newstrace.retrieval.exact import ScoredHit, TfidfRetriever, top_k


def benchmark(*, documents: int = 20_000, repeats: int = 30) -> dict[str, Any]:
    if documents < 1 or repeats < 1:
        raise ValueError("documents and repeats must be positive")
    ids = list(range(documents, 0, -1))
    texts = [
        f"shared coverage topic{i % 100} marker{i:06d} research finding" for i in range(documents)
    ]
    retriever = TfidfRetriever(ids, texts)
    reference_matrix = retriever.matrix.tocsr()
    k = 10

    def reference(query: str, allowed_ids: set[int] | None) -> list[ScoredHit]:
        vector = retriever.vectorizer.transform([query])
        scores = (reference_matrix @ vector.T).toarray().ravel().astype(np.float32)
        if allowed_ids is not None:
            mask = np.isin(
                np.asarray(ids, dtype=np.int64),
                np.fromiter(allowed_ids, dtype=np.int64, count=len(allowed_ids)),
            )
            scores = np.where(mask, scores, -np.inf).astype(np.float32)
        return [
            ScoredHit(ids[int(row)], float(scores[row]), rank, "tfidf")
            for rank, row in enumerate(top_k(scores, k), start=1)
            if np.isfinite(scores[row]) and scores[row] > 0
        ]

    paths: dict[str, Callable[[str, set[int] | None], list[ScoredHit]]] = {
        "dense_reference": reference,
        "sparse_postings": lambda query, allowed: retriever.search(query, k=k, allowed_ids=allowed),
    }
    cases = []
    for name, query, allowed in [
        ("rare", "marker000000", None),
        ("topic", "topic0", None),
        ("common", "shared coverage", None),
        ("out_of_vocabulary", "unknownterm", None),
        ("rare_filtered", "marker000000", set(ids[::3])),
        ("common_filtered", "shared coverage", set(ids[::3])),
    ]:
        results = {path: search(query, allowed) for path, search in paths.items()}
        expected = results["dense_reference"]
        actual = results["sparse_postings"]
        same_ids = [h.article_id for h in actual] == [h.article_id for h in expected]
        error = max(
            (abs(a.score - b.score) for a, b in zip(actual, expected, strict=False)), default=0.0
        )
        if not same_ids or error > 1e-7:
            raise ValueError(f"sparse/reference mismatch in case {name}")
        samples: dict[str, list[float]] = {path: [] for path in paths}
        for search in paths.values():
            for _ in range(2):
                search(query, allowed)
        # Interleave paths and alternate the first path to reduce order effects.
        for repeat in range(repeats):
            ordered = list(paths.items())
            if repeat % 2:
                ordered.reverse()
            for path, search in ordered:
                started = time.perf_counter()
                search(query, allowed)
                samples[path].append((time.perf_counter() - started) * 1000.0)
        cases.append(
            {
                "case": name,
                "query": query,
                "allowed_ids_count": len(allowed) if allowed is not None else None,
                "nonzero_matches": int(
                    (retriever.vectorizer.transform([query]) @ retriever.matrix.T).nnz
                ),
                "returned_ids": [h.article_id for h in actual],
                "same_ids": same_ids,
                "max_absolute_score_difference": error,
                "timings": {
                    path: {
                        "p50_ms": float(np.median(values)),
                        "p95_ms": float(np.percentile(values, 95)),
                        "samples_ms": values,
                    }
                    for path, values in samples.items()
                },
            }
        )
    return {
        "schema_version": 1,
        "documents": documents,
        "repeats": repeats,
        "top_k": k,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "sparse_matrix_bytes": {
            "csr_reference": int(
                reference_matrix.data.nbytes
                + reference_matrix.indices.nbytes
                + reference_matrix.indptr.nbytes
            ),
            "csc_postings": retriever.memory_bytes(),
        },
        "cases": cases,
        "notes": [
            "Synthetic corpus; query transformation and top-k included, fitting excluded.",
            "Two warmups per path/case; interleaved alternating path order; no timing assertions.",
            "Only sparse matrix buffers counted; excludes vocabulary, IDs and working memory.",
            "Both representations coexist in this benchmark; production retains only CSC.",
            "SciPy multiplication may allocate corpus-sized workspace; common terms still visit "
            "the full corpus. This is not a live API or quality benchmark.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.documents < 1 or args.repeats < 1:
        parser.error("--documents and --repeats must be positive")
    print(json.dumps(benchmark(documents=args.documents, repeats=args.repeats), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
