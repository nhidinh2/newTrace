# Architecture

NewsTrace is a single Python package (`src/newstrace`) with four entry points —
CLI, FastAPI, Streamlit and the experiment scripts — over one SQLite database.
There is no queue, no worker pool and no service mesh: the local benchmarks in
`artifacts/experiments/` do not yet justify any of them.

## Data flow

```mermaid
flowchart TD
    A["GDELT DOC 2.0 / RSS / fixtures"] --> B["normalize.py<br/>canonical URL, UTC, language"]
    B --> C["deduplicate.py<br/>URL, hashes, title similarity, SimHash"]
    C --> D["(articles)"]
    D --> E["registry.py<br/>cached embeddings"]
    E --> F["projection.py<br/>identity / SVD / Gaussian RP / sparse RP"]
    E --> G["clustering/online.py<br/>windowed streaming assignment"]
    G --> H["(story_clusters, cluster_memberships)"]
    H --> I["claims/extract + compare<br/>repeated / single-source / unclear"]
    H --> J["graph/build.py<br/>article-source-story-claim-entity"]
    I --> K["summarization/extractive.py<br/>cited statements"]
    J --> L["graph/pagerank.py<br/>personalized PageRank"]
    F --> M["retrieval/exact.py<br/>cosine + TF-IDF"]
    M --> N["search.py<br/>filter, rerank, explain"]
    L --> N
    K --> O["api/ + app/streamlit_app.py"]
    N --> O
```

## Module map

| Module | Responsibility |
| --- | --- |
| `config.py` | Environment-driven settings, topic and source-policy YAML |
| `db.py`, `models.py` | Engine/session management and the ORM schema |
| `ingestion/` | Source adapters, HTTP policy, normalisation, deduplication, run auditing |
| `representations/` | Embedding backends, the embedding cache, projectors |
| `clustering/` | Streaming assignment and rule-based labelling |
| `retrieval/` | Exact cosine, BM25/FTS5 and TF-IDF search, the index cache, the approximate index, reranking, explanations |
| `claims/` | Claim extraction, cross-source comparison, evidence persistence |
| `graph/` | Typed news graph and personalized PageRank |
| `summarization/` | Grounded extractive summaries; optional LLM adapter |
| `evaluation/` | Metrics, chronological split, threshold tuning, the compression, approximate-retrieval and BEIR runners, reports |
| `stories.py`, `search.py`, `pipeline.py` | Service layer shared by every entry point |

## Design decisions

**Embeddings are pluggable, with a working default.** `sentence-transformers` is
an optional extra. When it is missing, `build_embedder` falls back to a
deterministic feature-hashing embedder so ingest, clustering, search and the
whole experiment suite still run offline. Cosine similarity is not comparable
across the two backends, so the clustering threshold is stored per backend
(`cluster_threshold`, `cluster_threshold_hashing`) and
`clustering.online.default_threshold` picks the right one.

**One blob per embedding.** `EmbeddingRecord` stores a float32 `LargeBinary`
keyed by `(article, model, method, dimension, fit_version)`. Compressed
representations are additional rows, so several representations coexist and
search can switch between them at query time.

**Clustering is single-pass and windowed.** `OnlineClusterer` only compares an
incoming article against clusters active in the recent window, and updates
centroids incrementally, so memory grows with live clusters rather than with
articles seen. Near-duplicates follow the article they duplicate and never move
a centroid or a source count.

**Duplicates are preserved, never deleted.** They stay queryable, carry
`duplicate_of_article_id` and a reason, and are excluded from
`distinct_domain_count`, independent-source counts and default search results.

**Every ranking is explainable.** `ScoredHit.signals` carries each contributing
signal and `retrieval/explain.py` renders it. There is no publisher-reputation
term anywhere, because it could not be explained or justified.

**Fitting is chronological.** Projectors and the clustering threshold are fitted
on the earliest 60% / next 20% of articles; the final numbers come from the last
20%. `ChronologicalSplit.assert_no_leakage` is called before every experiment.

**Indexes are built once per process, not once per query.** A search used to
read every stored blob, stack it and normalise it -- 230 ms against a 6 ms
scan. `retrieval/index.py` caches one retriever per `(database, method,
dimension, fit_version)` and keeps it honest two ways: a `(count, max id)`
aggregate is re-read before every use, which catches another process
ingesting and lets the matrix be *extended* rather than rebuilt; and
`store_vectors` calls `invalidate`, because rewriting a vector in place
changes neither number. The database is part of the key, so rebinding the
engine cannot serve the previous corpus.

**Duplicate candidates come from an index, not a window scan.** Each article
writes blocking keys into `article_signatures`: eight 8-bit SimHash bands over
the excerpt, and the prefix-filter tokens of the headline (both raw and
masthead-stripped). Both are *complete* for the rules they serve -- any pair
within seven flipped bits shares a band, and a blended title score of 0.9
requires a token Jaccard of 0.8, which is the bound the prefix is cut at -- so
the verdicts are identical to the exhaustive scan they replace, not merely
close. Token order inside the prefix filter is a fixed hash, never corpus
frequency, because a frequency order would change as the corpus grows and
silently invalidate keys written earlier.

**Full text lives in SQLite, not in Python.** `articles_fts` (FTS5) backs both
the `entity` filter and a BM25 retrieval method. It has no ORM model, so
`migrations/env.py` hides it from autogenerate and `db.create_all` shares the
migration's DDL string. Everything in `retrieval/fulltext.py` degrades to
`None` rather than raising, so a database predating the table still serves
search.

**The approximate index is written out, not imported.** `retrieval/ann.py`
implements IVF with optional product quantisation on top of numpy and
scikit-learn's k-means. A FAISS dependency would make the offline quickstart
conditional on a platform wheel, and the interesting part -- the recall
against exact retrieval, and how it trades against the compression arm -- is
not in the library.

## Persistence

SQLite via SQLAlchemy 2.x, with Alembic migrations in `migrations/`.
`IngestionRun` and `EvaluationRun` record configuration, seed, git commit,
counts, failures and artifact paths, so any run can be traced back to the code
and settings that produced it.

## Portable story research dossiers

`GET /stories/{story_id}/export` downloads a versioned JSON dossier;
`?format=markdown` downloads its readable companion. Missing stories return 404
and unsupported formats return 422. The Story page exposes the same service in
**Export research dossier → Prepare downloads**. Both UI downloads share one
capture time; another render clears them, and preparing again reads current
committed data. Downloads do not rerun the page. The UI extra requires Streamlit
1.49 or newer for the existing stretch-width tables. Preparation is explicit
because large stories may contain many stored passages.

`newstrace.dossier` reads recorded state without embedding, summarization, claim
extraction, network calls, or database writes. The `newstrace.story-dossier.v1`
JSON contract includes the application version, UTC capture time, current story
report counts, source inventory, and every stored claim and evidence row. Report
counts are recomputed from memberships rather than denormalized story counters.
Distinct non-copy domains exclude missing domains and marked copies; they are a
source-diversity proxy, not verified editorial independence. The export does not
apply UI filters or the Claims tab's 30-claim display cap.

Inventory order is story reports by UTC publication time (undated last), then
referenced reports outside the story in the same order, with article IDs breaking
ties. Claims and their evidence use ascending stored IDs. Evidence preserves the
stored passage, extraction-time offsets, stance and heuristic confidence. Its
`source_status` is `in_story`, `outside_story`, or `missing_article`. Outside
references are included once in the article inventory, excluded from story
counts, and never expanded recursively. Missing historical article references
retain their evidence and IDs; normal enforced deletions cascade evidence away.
Copy flags, direct parent IDs, detection rule and similarity remain inspectable;
this export does not resolve copy chains or infer new contradictions.

A cold API export performs four SELECTs: story metadata, report memberships,
claims, and evidence left-joined with source articles through the story's claims.
There are no per-claim queries or variable-sized ID lists. Preparing from the
already loaded UI bundle needs the latter two reads. SQL work, hydrated objects,
serialized output and Streamlit download memory grow with story/evidence volume;
this is not a bounded-memory or streaming archive. The reads do not constitute
an atomic database snapshot during concurrent ingestion.

JSON preserves stored text and URLs; Markdown renders escaped literal text and
only links HTTP(S) URLs. Fixed numeric filenames avoid using untrusted headlines
in download headers. API downloads use `no-store` and `nosniff`. Neither format
includes embedding payloads, credentials, arbitrary source-adapter metadata or
raw ingestion payloads. Available article excerpts and stored claim passages do
not constitute full-text backups or publisher archives. The included notes state
these limits and explain why repetition, confidence, missing evidence and
publication order cannot establish truth or original reporting. Deterministic
serialization assumes the same capture time, database contents and application
version; no external authenticity claim is made.
