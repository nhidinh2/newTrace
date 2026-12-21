"""Run the compression sweep against a public IR benchmark.

The live sweep's honest conclusion is that *23 silver-labelled queries cannot
separate these representations*. That is a statement about the judgments, not
about the representations, and no amount of re-running it on the same corpus
fixes it: the labels are derived from the system's own clustering, and there
are too few of them for an interval to exclude zero.

A BEIR dataset supplies what the live corpus cannot -- hundreds of queries
with human relevance judgments, on text with real paraphrase -- and the
pipeline is representation-agnostic, so the identical projectors can be
measured there. Nothing here touches the NewsTrace database: it is an external
check on the compression claim, deliberately kept separate from the live
system's own evaluation.

Datasets are read in BEIR's published layout::

    <root>/<dataset>/corpus.jsonl      {"_id", "title", "text"}
    <root>/<dataset>/queries.jsonl     {"_id", "text"}
    <root>/<dataset>/qrels/test.tsv    query-id \\t corpus-id \\t score

``scripts/run_beir.py --download`` fetches and unpacks one; the fetch is the
only part of this project that needs the network, and it is opt-in.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from newstrace.config import Settings, get_settings
from newstrace.evaluation.retrieval import bootstrap_intervals, evaluate_rankings
from newstrace.logging import get_logger
from newstrace.representations.embedder import Embedder, get_embedder
from newstrace.representations.projection import make_projector
from newstrace.retrieval.exact import DenseRetriever, TfidfRetriever
from newstrace.utils import set_global_seed

logger = get_logger(__name__)

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"

# Small enough to embed on a laptop CPU, and all three carry human judgments.
SUGGESTED = ("scifact", "nfcorpus", "arguana")


@dataclass
class BeirConfig:
    dataset: str = "scifact"
    data_dir: str = "data/beir"
    methods: list[str] = field(default_factory=lambda: ["full", "svd", "gaussian_rp", "sparse_rp"])
    dimensions: list[int] = field(default_factory=lambda: [32, 64, 128, 256])
    split: str = "test"
    top_k: int = 10
    max_documents: int | None = None
    max_queries: int | None = None
    include_tfidf: bool = True
    fit_fraction: float = 0.6
    seed: int = 549

    def __post_init__(self) -> None:
        _validate_selection(self)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BeirDataset:
    name: str
    doc_ids: list[str]
    documents: list[str]
    query_ids: list[str]
    queries: list[str]
    # query id -> {doc id: graded relevance}
    qrels: dict[str, dict[str, float]]
    input_audit: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.doc_ids)


def dataset_dir(config: BeirConfig, settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    root = Path(config.data_dir)
    if not root.is_absolute():
        root = settings.resolve(root)
    return root / config.dataset


def download(config: BeirConfig, settings: Settings | None = None) -> Path:
    """Fetch and unpack one BEIR dataset. Requires network access."""
    import httpx

    target = dataset_dir(config, settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    if (target / "corpus.jsonl").exists():
        logger.info("%s is already present at %s", config.dataset, target)
        return target

    url = BEIR_URL.format(dataset=config.dataset)
    archive = target.parent / f"{config.dataset}.zip"
    logger.info("Downloading %s", url)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        with archive.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1 << 20):
                handle.write(chunk)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target.parent)
    archive.unlink(missing_ok=True)
    logger.info("Unpacked %s to %s", config.dataset, target)
    return target


def _validate_selection(config: BeirConfig) -> None:
    for name in ("max_documents", "max_queries", "top_k"):
        value = getattr(config, name)
        if value is None and name != "top_k":
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(config.fit_fraction, bool)
        or not isinstance(config.fit_fraction, (int, float))
        or not math.isfinite(config.fit_fraction)
        or not 0 < config.fit_fraction <= 1
    ):
        raise ValueError("fit_fraction must be finite and in (0, 1]")


def _input_lines(path: Path, hashes: dict[str, str], key: str) -> Iterator[str]:
    """Hash the exact bytes consumed, including blank lines and line endings."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            digest.update(raw)
            try:
                yield raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path} line {line_number}: invalid UTF-8") from exc
    hashes[key] = digest.hexdigest()


def _jsonl_records(path: Path, hashes: dict[str, str]) -> Iterator[tuple[str, dict[str, Any]]]:
    for line_number, line in enumerate(_input_lines(path, hashes, path.name), 1):
        if not line.strip():
            continue
        context = f"{path} line {line_number}"
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{context}: invalid JSON") from exc
        if not isinstance(record, dict):
            raise ValueError(f"{context}: expected a JSON object")
        yield context, record


def _identifier(value: object, context: str, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {kind} ID must be a nonempty string")
    # IDs are opaque: do not silently trim or coerce them to another identity.
    return value


def _text(record: dict[str, Any], key: str, context: str, *, nullable: bool = False) -> str:
    value = record.get(key, "")
    if value is None and nullable:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{context}: {key} must be a string")
    return value


def _missing_references(missing: set[str], path: Path, kind: str) -> None:
    if missing:
        examples = ", ".join(repr(item) for item in sorted(missing)[:5])
        raise ValueError(
            f"{path}: missing {len(missing)} positive-qrel {kind} IDs (first five: {examples})"
        )


def load_dataset(config: BeirConfig, settings: Settings | None = None) -> BeirDataset:
    """Validate full input files before selecting a query/corpus prefix.

    All positive references must resolve even outside the requested prefixes.
    Nonpositive judgments are counted but excluded from binary relevance.
    """
    _validate_selection(config)
    root = dataset_dir(config, settings)
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels" / f"{config.split}.tsv"
    for path in (corpus_path, queries_path, qrels_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/run_beir.py --download "
                f"--dataset {config.dataset}` first (this step needs the network)."
            )

    hashes: dict[str, str] = {}
    qrels: dict[str, dict[str, float]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    positive_qrels = 0
    reader = csv.reader(
        _input_lines(qrels_path, hashes, f"qrels/{config.split}.tsv"),
        delimiter="\t",
        strict=True,
    )
    first = True
    try:
        for row in reader:
            if not row:
                continue
            if first and [cell.strip() for cell in row] in (
                ["query-id", "corpus-id", "score"],
                ["query_id", "corpus_id", "score"],
            ):
                first = False
                continue
            first = False
            context = f"{qrels_path} line {reader.line_num}"
            if len(row) != 3:
                raise ValueError(f"{context}: expected three tab-separated qrel fields")
            query_id = _identifier(row[0], context, "query")
            doc_id = _identifier(row[1], context, "document")
            try:
                graded = float(row[2])
            except ValueError as exc:
                raise ValueError(f"{context}: score must be finite numeric relevance") from exc
            if not math.isfinite(graded):
                raise ValueError(f"{context}: score must be finite numeric relevance")
            pair = (query_id, doc_id)
            if pair in seen_pairs:
                raise ValueError(f"{context}: duplicate qrel pair {pair!r}")
            seen_pairs.add(pair)
            if graded > 0:
                qrels.setdefault(query_id, {})[doc_id] = graded
                positive_qrels += 1
    except csv.Error as exc:
        raise ValueError(f"{qrels_path} line {reader.line_num}: invalid TSV") from exc

    if not qrels:
        raise ValueError(f"{qrels_path}: no positive relevance judgments")

    judged_queries = set(qrels)
    query_ids: list[str] = []
    queries: list[str] = []
    seen_query_ids: set[str] = set()
    for context, record in _jsonl_records(queries_path, hashes):
        query_id = _identifier(record.get("_id"), context, "query")
        if query_id in seen_query_ids:
            kind = "judged query" if query_id in judged_queries else "query"
            raise ValueError(f"{context}: duplicate {kind} ID: {query_id!r}")
        seen_query_ids.add(query_id)
        text = _text(record, "text", context)
        if query_id in judged_queries:
            query_ids.append(query_id)
            queries.append(text)
    _missing_references(judged_queries - seen_query_ids, queries_path, "query")
    all_required = {doc for query in qrels.values() for doc in query}
    if config.max_queries is not None:
        query_ids, queries = query_ids[: config.max_queries], queries[: config.max_queries]
    qrels = {qid: qrels[qid] for qid in query_ids}

    # Every judged document stays in the pool even when --max-documents trims
    # the corpus: dropping a relevant document would inflate every method's
    # score identically and quietly change what the numbers mean.
    required = {doc for query in qrels.values() for doc in query}
    doc_ids: list[str] = []
    documents: list[str] = []
    seen_doc_ids: set[str] = set()
    for context, record in _jsonl_records(corpus_path, hashes):
        doc_id = _identifier(record.get("_id"), context, "document")
        if doc_id in seen_doc_ids:
            raise ValueError(f"{context}: duplicate document ID: {doc_id!r}")
        seen_doc_ids.add(doc_id)
        title = _text(record, "title", context, nullable=True).strip()
        body = _text(record, "text", context, nullable=True).strip()
        over_budget = config.max_documents is not None and len(doc_ids) >= config.max_documents
        if over_budget and doc_id not in required:
            continue
        doc_ids.append(doc_id)
        documents.append(f"{title}. {body}" if title else body)
    _missing_references(all_required - seen_doc_ids, corpus_path, "document")

    audit = {
        "schema_version": 1,
        "file_sha256": hashes,
        "corpus_documents": len(seen_doc_ids),
        "query_records": len(seen_query_ids),
        "positive_queries": len(judged_queries),
        "unjudged_queries": len(seen_query_ids - judged_queries),
        "qrel_rows": len(seen_pairs),
        "positive_qrels": positive_qrels,
        "nonpositive_qrels": len(seen_pairs) - positive_qrels,
        "selected_documents": len(doc_ids),
        "selected_queries": len(query_ids),
        "selected_positive_qrels": sum(len(v) for v in qrels.values()),
        "documents_truncated": len(doc_ids) < len(seen_doc_ids),
        "queries_truncated": len(query_ids) < len(judged_queries),
        "all_positive_references_resolved": True,
    }
    return BeirDataset(config.dataset, doc_ids, documents, query_ids, queries, qrels, audit)


def _embed(texts: Sequence[str], embedder: Embedder, *, batch_size: int = 256) -> np.ndarray:
    blocks = []
    for start in range(0, len(texts), batch_size):
        block = embedder.encode(list(texts[start : start + batch_size]))
        blocks.append(np.asarray(block, dtype=np.float32))
        logger.info("Embedded %s/%s documents", min(start + batch_size, len(texts)), len(texts))
    return np.vstack(blocks).astype(np.float32) if blocks else np.zeros((0, 0), dtype=np.float32)


def run_beir(
    config: BeirConfig | None = None, *, settings: Settings | None = None
) -> dict[str, Any]:
    """Run the sweep on a BEIR dataset and return the metrics document."""
    settings = settings or get_settings()
    config = config or BeirConfig()
    set_global_seed(config.seed)

    dataset = load_dataset(config, settings)
    embedder = get_embedder(settings)
    logger.info(
        "%s: %s documents, %s judged queries, embedder=%s",
        dataset.name,
        len(dataset),
        len(dataset.query_ids),
        embedder.name,
    )

    started = time.perf_counter()
    matrix = _embed(dataset.documents, embedder)
    embed_seconds = time.perf_counter() - started

    row_by_doc = {doc_id: index for index, doc_id in enumerate(dataset.doc_ids)}
    # Metric keys are opaque identities. Text is only retrieval input: distinct
    # BEIR query IDs can share wording but carry different relevance judgments.
    # Graded scores are binarised because the aggregate metrics take a set.
    judgments: dict[str, set[int]] = {}
    for query_id in dataset.query_ids:
        relevant = {row_by_doc[doc_id] for doc_id in dataset.qrels[query_id]}
        if relevant:
            judgments[query_id] = relevant
    queries = [
        (qid, text)
        for qid, text in zip(dataset.query_ids, dataset.queries, strict=True)
        if qid in judgments
    ]
    if not queries:
        raise ValueError("no judged queries survived; check the qrels split")

    # The projectors are fitted on a held-out slice of the corpus, as they are
    # on the live corpus -- fitting on everything would let the projection see
    # the documents it is later scored on.
    rng = np.random.default_rng(config.seed)
    order = rng.permutation(len(dataset.doc_ids))
    fit_rows = order[: max(2, int(config.fit_fraction * len(order)))]
    fit_matrix = matrix[fit_rows]

    results: list[dict[str, Any]] = []
    baseline_rows: list[dict[str, Any]] | None = None
    baseline_rankings: dict[str, list[int]] | None = None
    row_ids = list(range(len(dataset.doc_ids)))
    per_query: list[dict[str, Any]] = []
    text_by_query = dict(queries)

    def record_queries(
        method: str,
        dimension: int,
        rows: list[dict[str, object]],
        rankings: dict[str, list[int]],
    ) -> None:
        for row in rows:
            query_id = str(row["query"])
            per_query.append(
                {
                    **{key: value for key, value in row.items() if key != "query"},
                    "query_id": query_id,
                    "query_text": text_by_query[query_id],
                    "method": method,
                    "dimension": dimension,
                    "ranked_document_ids": [dataset.doc_ids[i] for i in rankings[query_id]],
                    "relevant_document_ids": [
                        dataset.doc_ids[i] for i in sorted(judgments[query_id])
                    ],
                }
            )

    for method in config.methods:
        dimensions = (
            [0] if method == "full" else [d for d in config.dimensions if d < matrix.shape[1]]
        )
        for dimension in dimensions:
            projector = make_projector(method, dimension, random_seed=config.seed)
            fit_start = time.perf_counter()
            projector.fit(fit_matrix)
            fit_seconds = time.perf_counter() - fit_start
            projected = projector.transform(matrix)

            retriever = DenseRetriever(row_ids, projected, method=method, projector=projector)
            vectors = [retriever.embed_query(text) for _, text in queries]
            rankings: dict[str, list[int]] = {}
            latency: list[float] = []
            for (query_id, _), vector in zip(queries, vectors, strict=True):
                start = time.perf_counter()
                hits = retriever.search(vector, k=config.top_k)
                latency.append((time.perf_counter() - start) * 1000.0)
                rankings[query_id] = [h.article_id for h in hits]

            metrics, rows = evaluate_rankings(rankings, judgments, baseline=baseline_rankings)
            if method == "full":
                baseline_rows, baseline_rankings = rows, rankings
            intervals = bootstrap_intervals(
                rows, baseline_rows=None if method == "full" else baseline_rows, seed=config.seed
            )
            actual_dimension = (
                int(projector.dimension) if method != "full" else int(matrix.shape[1])
            )
            record_queries(method, actual_dimension, rows, rankings)
            results.append(
                {
                    "method": method,
                    "dimension": actual_dimension,
                    **metrics.as_dict(),
                    "index_memory_mib": round(retriever.memory_bytes() / 1048576, 4),
                    "p95_ms": round(float(np.percentile(latency, 95)), 4),
                    "fit_seconds": round(fit_seconds, 3),
                    "intervals": intervals,
                }
            )
            logger.info("%s d=%s nDCG@10=%.4f", method, projector.dimension, metrics.ndcg_at_10)

    if config.include_tfidf:
        lexical = TfidfRetriever(row_ids, dataset.documents)
        rankings = {}
        latency = []
        for query_id, text in queries:
            start = time.perf_counter()
            hits = lexical.search(text, k=config.top_k)
            latency.append((time.perf_counter() - start) * 1000.0)
            rankings[query_id] = [h.article_id for h in hits]
        metrics, rows = evaluate_rankings(rankings, judgments, baseline=baseline_rankings)
        record_queries("tfidf", 0, rows, rankings)
        results.append(
            {
                "method": "tfidf",
                "dimension": 0,
                **metrics.as_dict(),
                "index_memory_mib": round(lexical.memory_bytes() / 1048576, 4),
                "p95_ms": round(float(np.percentile(latency, 95)), 4),
                "fit_seconds": 0.0,
                "intervals": bootstrap_intervals(
                    rows, baseline_rows=baseline_rows, seed=config.seed
                ),
            }
        )

    return {
        "dataset": {
            "name": dataset.name,
            "documents": len(dataset),
            "queries": len(queries),
            "judgment_source": "human (BEIR qrels, binarised)",
            "embedding_model": embedder.name,
            "embed_seconds": round(embed_seconds, 2),
            "input_audit": dataset.input_audit,
        },
        "config": config.as_dict(),
        "results": results,
        "per_query": per_query,
        "notes": [
            "Relevance is binarised: a graded qrel of 2 counts the same as 1.",
            "Every positive qrel resolves in the full input files before limits are applied. "
            "Nonpositive qrels are counted but excluded from relevance; queries without "
            "positive qrels are not scored.",
            "Document limits retain all positive-qrel documents for selected queries and "
            "may be exceeded. A reduced candidate pool changes retrieval difficulty; "
            "limited runs are not full-dataset benchmark results.",
            "Input SHA-256 fingerprints identify the exact local bytes read, not upstream "
            "authenticity or model weights. Files are read separately, not as an atomic snapshot.",
            "Queries are scored and paired by BEIR query ID; identical text does not merge "
            "distinct judgments. per_query.jsonl records each configuration's query scores "
            "and document IDs.",
            "Projectors are fitted on a random 60% of the corpus and scored on every "
            "document, mirroring the chronological fit used on the live corpus.",
        ],
    }


def render_table(metrics: dict[str, Any]) -> str:
    """Markdown summary, in the same shape as the live results table."""
    dataset = metrics.get("dataset", {})
    lines = [
        f"# BEIR: {dataset.get('name', '?')}",
        "",
        f"{dataset.get('documents', 0)} documents, {dataset.get('queries', 0)} judged queries, "
        f"embedder `{dataset.get('embedding_model', '?')}`.",
        "",
    ]
    audit = dataset.get("input_audit")
    if audit:
        limited = audit["documents_truncated"] or audit["queries_truncated"]
        lines.extend(
            [
                "## Input audit",
                "",
                (
                    "**Limited run — not a full-dataset benchmark result.**"
                    if limited
                    else "Full dataset selection: all positive-judged queries and corpus documents."
                ),
                "",
                "| Population | Full input | Selected |",
                "| --- | ---: | ---: |",
                f"| Corpus documents | {audit['corpus_documents']} | "
                f"{audit['selected_documents']} |",
                f"| Positive-judged queries | {audit['positive_queries']} | "
                f"{audit['selected_queries']} |",
                f"| Positive qrels | {audit['positive_qrels']} | "
                f"{audit['selected_positive_qrels']} |",
                "",
                f"All positive references resolved. {audit['unjudged_queries']} query records "
                f"without positive judgments were not scored; {audit['nonpositive_qrels']} "
                "nonpositive qrels were excluded from binary relevance.",
                "",
                "Input file SHA-256:",
                "",
            ]
        )
        lines.extend(f"- `{name}`: `{digest}`" for name, digest in audit["file_sha256"].items())
        lines.append("")
    else:
        lines.extend(["Input audit unavailable for this historical artifact.", ""])
    lines.extend(
        [
            "| Retrieval | dim | queries | nDCG@10 | Recall@10 | top-10 overlap | Index | p95 | "
            "delta nDCG vs full (95% CI) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in metrics.get("results", []):
        delta = (row.get("intervals") or {}).get("ndcg_at_10_delta")
        ci = (
            f"{delta['mean']:+.3f} [{delta['lo']:+.3f}, {delta['hi']:+.3f}]"
            if delta
            else "baseline"
        )
        lines.append(
            f"| {row['method']} | {row['dimension'] or '-'} | {row.get('queries', '-')} | "
            f"{row['ndcg_at_10']:.3f} | "
            f"{row['recall_at_10']:.3f} | {row['topk_overlap_at_10']:.2f} | "
            f"{row['index_memory_mib']:.2f} MiB | {row['p95_ms']:.2f} ms | {ci} |"
        )
    lines.append("")
    for note in metrics.get("notes", []):
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"
