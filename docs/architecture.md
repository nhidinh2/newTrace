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

**Full-vector backfill has its own transaction boundary.**
`representations/backfill.py` and `newstrace backfill-embeddings` fill absent full
records without calling the indexing pipeline, clusterer, claim extractor or
compressed-projector loader. The actual cached encoder supplies model name and
width. Newest-fit lookup is scoped to both; an explicit existing fit can be
pinned for resume, and `identity` is used when no full fit exists.

A keyset scan freezes the upper article ID at startup. Each batch uses a fresh
owned session, selects at most 400 article rows and their matching existing IDs,
encodes only missing texts, validates the whole output shape and finite float32
values, then commits atomically. Only after commit do counters and the last-ID
checkpoint advance. Earlier successful batches survive a later encode, flush or
commit failure. Concurrent uniqueness conflicts fail the batch rather than
replace stored data. Pause other embedding writers; this is not a snapshot of
article text or a distributed worker/locking system.

Retained article/vector objects are bounded by batch size, while SQL still scans
the selected population. Zero vectors from empty hashing inputs are allowed.
The result includes actual model, dimension, preprocessing version, selected
fit, fixed upper ID, last successful ID, scanned/present/missing/written counts
and window completion. Preview mode does no encoding or vector writes; the
normal CLI bootstrap may create an absent database schema. Initialization may
load/download the configured optional model, just as normal ingestion does.

Only absence is repaired: existing null, wrong-size, nonfinite, stale-text or
wrong-preprocessing rows under the same identity remain untouched and count as
already present. The operation does not certify coverage, values or relevance.
Resume requires unchanged database and encoder/preprocessing settings; rerun
from zero if they change. Appending rows invalidates this process's full index
cache; other processes detect appended rows through their ordinary signatures.
Compressed fits and all story/evidence state remain intact, but appending to the
selected full fit changes its document population. Readers must still scope
vectors to the intended model/dimension/fit.

**Clustering is single-pass and windowed.** `OnlineClusterer` only compares an
incoming article against clusters active in the recent window, and updates
centroids incrementally, so memory grows with live clusters rather than with
articles seen. Near-duplicates follow the article they duplicate and never move
a centroid or a source count.

Clustering assignment accepts nonempty one-dimensional real vectors with finite
values representable in float32. Zero vectors remain supported. `assign_many`
requires a two-dimensional matrix with exactly one row per article and validates
all values before its first assignment; malformed matrices therefore cannot
leave a partially assigned batch. Candidate and duplicate-linked story centroids
must match the incoming width and be finite. Dimension changes require a fresh
clustering replay; incompatible or corrupt stored centroids raise an explicit
error rather than silently accepting a membership. Existing corrupt data is not
repaired automatically. Scoring and centroid arithmetic use float64 intermediates
to avoid overflow for large finite float32 inputs; stored blobs remain float32.
This can change scores at rounding boundaries and does not establish a measured
clustering-quality gain. The caller still owns the transaction: roll it back on
stored-state incompatibilities or other execution failures, including failures
after earlier valid batch rows. Publication ordering, duplicate links and the
centroid weighting rule are otherwise unchanged.

**Duplicates are preserved, never deleted.** They stay queryable, carry
`duplicate_of_article_id` and a reason, and are excluded from
`distinct_domain_count`, independent-source counts and default search results.

**Every ranking is explainable.** `ScoredHit.signals` carries each contributing
signal and `retrieval/explain.py` renders it. There is no publisher-reputation
term anywhere, because it could not be explained or justified.

**Story exploration is opt-in and follows reranking.** `SearchRequest.one_per_story`
(also exposed by the API, CLI and Streamlit) expands the retrieval budget to
`min(1000, max(100, top_k * 10))`. Filters and duplicate exclusion run as before;
signal and optional PageRank reranking run on this candidate pool. A single
membership query then supports a greedy pass: retain the first report for each
story, keeping unclustered articles separately, before truncating to `top_k`.
Scores, signals, excerpts and source links are retained; displayed ranks are
renumbered. With PageRank the larger graph can change scores compared with
ordinary article search. Normal search retains its existing candidate budget.

Memberships can contain historical multi-story rows. A retained report reserves
all of its story IDs, so no two retained reports share any membership. The
smallest ID is the deterministic `story_id` used for navigation; this does not
merge clusters or infer source independence. `collapsed_candidates` counts
additional same-story reports omitted across the whole pool, including beyond
the displayed `top_k`. The response preserves the requested `one_per_story`
flag even for empty or unavailable representations. Notes disclose a saturated
candidate pool and fewer-than-requested results. The cap bounds hydrated
articles and graph size, not the underlying dense scan, TF-IDF fit or BM25
overfetch. No guarantee of exhaustive story recall is made, and the existing
article-level retrieval evaluation remains unchanged.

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
engine cannot serve the previous corpus. Bind object identity is used instead
of the URL: two `sqlite:///:memory:` engines are separate corpora even when
their row counts and primary keys match. Rebinding a connection conservatively
uses a separate cache namespace as well.

**Uncommitted indexes stay in their writing transaction.** ORM embedding and
projector writes, plus article deletions that can cascade to embeddings, are
tracked at flush. A writer can search its pending vectors without publishing
them to other sessions or mutating a shared index during append. Its private
entries are discarded when the root transaction commits, rolls back or closes;
savepoint completion discards private snapshots too. Rewrites/deletes evict
shared entries at flush and again at root completion, since a concurrent reader
may have cached the old committed data in between. Committed append-only
ingestion still extends the shared matrix in place; read-only sessions on the
same engine reuse it across requests. The existing entry limit also bounds
private entries. These rules govern the cache, not database isolation: callers
should request the index again after writes or transaction boundaries. Retained
retriever references are not refreshed by invalidation, and committed appends
can extend shared references in place.

Bulk SQL bypasses ORM flush tracking. Such writers must call
`invalidate(method, session=writing_session)` after each batch of changes and
before searching; the session argument marks subsequent cached reads private
until transaction completion. The legacy session-free call only clears current
entries. Cross-process in-place rewrites still require explicit invalidation or
process restart; `(count, max id)` detects population changes, not all possible
replacement/update sequences. Long-lived database snapshots require their own
transaction/isolation policy; this cache does not implement multi-version
database snapshots.

Connection-bound sessions always use private entries. When the caller owns an
outer `Connection` transaction, it must also call `invalidate` after completing
that outer transaction: Session lifecycle events cannot observe its eventual
commit or rollback. Transactions already open when the cache module is imported
also use private entries conservatively, because their earlier flushes could
not be observed. `store_vectors` explicitly marks its writing session too.

**Duplicate candidates are filtered before the scoring cap.** Each article
writes blocking keys into `article_signatures`: eight 8-bit SimHash bands over
the excerpt, and the prefix-filter tokens of the headline (both raw and
masthead-stripped). Both are *complete* at the default thresholds -- any pair
within seven flipped bits shares a band, and a blended title score of 0.9
requires a token Jaccard of 0.8, which is the bound the prefix is cut at -- so
blocking itself preserves eligible matches. Known copies and dated originals
outside the inclusive publication window are excluded in SQL **before** ranking
by shared-key count and article ID, then taking `near_duplicate_max_candidates`
(default 400). Undated originals remain eligible; an undated incoming report
has no time restriction. The cap still limits recall if the eligible pool is
larger than the budget; it does not guarantee exhaustive-scan parity.

Stored keys were built for title >= 0.9 and excerpt >= 0.92. Lowering either
threshold switches to an eligible-window scan, including reports without shared
keys, with the same ranking and cap. This avoids silently applying an invalid
blocking guarantee; it can cost more SQL work and remains cap-limited. Thresholds
must be finite in [0, 1], window hours nonnegative and the cap positive. Each
signal must pass its own inclusive threshold: title takes precedence when it
passes, otherwise excerpt SimHash is checked. Equal accepted scores choose the
smallest article ID. Exact canonical URL, text-hash and title-hash checks retain
their existing precedence and are not window- or cap-limited. Existing copy
labels are not recomputed, and these heuristics do not verify independence.

Token order inside the prefix filter is a fixed hash, never corpus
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

Claim reads use a fixed query budget. `claims.evidence.load_claims` reads the
ordered claims once, then their evidence joined to source articles once. The
evidence query filters through the story's claims instead of passing a list of
IDs, avoiding parameter limits for large stories. Claims without evidence remain
visible; confidence/claim-ID ordering and evidence-ID ordering are preserved.
The API and Streamlit share `claim_to_schema`, which consumes those preloaded
articles without further queries or repeated scans of the story's article list.
`GET /stories/{id}/claims` uses three SELECTs for a nonempty story (including
existence checking), two for a story with no claims, and one for an unknown ID.
This bounds database round trips; returned rows and memory still grow with the
amount of evidence. It makes no wall-clock latency claim.

SQLite via SQLAlchemy 2.x, with Alembic migrations in `migrations/`.
`IngestionRun` and `EvaluationRun` record configuration, seed, git commit,
counts, failures and artifact paths, so any run can be traced back to the code
and settings that produced it.

### Corpus coverage audit

`coverage.corpus_coverage` serves `GET /health/coverage` and the Streamlit
Health page. Two aggregate SELECTs return whole-corpus counters and a bounded
page of source groups, without loading article text or ORM relationships.
A correlated membership EXISTS counts an article once even if historical data
assigns it to multiple stories. Source keys are lowercased and space-trimmed
without changing stored provenance; missing keys share one null group.
Counts partition each population by detected-copy flag, publication-date
presence and membership presence. Retrieval time never fills a missing date.

Known-domain totals exclude the unknown group. Source rows order by article
count descending and domain ascending, with unknown last on count ties. The API
returns requested limit/offset even for empty or out-of-range pages, while UI
controls reset on page-size changes and clamp after corpus shrinkage. The chart
and table show the current page; counters always describe all stored reports.
The audit does not interpret ingestion status, model coverage, extraction
quality, source ownership, detector recall or clustering accuracy.

This bounds round trips and returned rows, not work: aggregation still scans
the stored article population and groups domains. The two reads are live views
under the caller's database isolation; concurrent ingestion can move pages or
make totals and rows momentarily differ. No background cache, external request,
model initialization or database migration is required by the audit service.

### Inspectable timeline comparisons

`stories.build_timeline` and `timeline_evidence.assess_report_sentences` serve
both the Story page and `GET /stories/{id}/timeline`. Non-duplicate reports sort
by UTC publication time and article ID, with missing dates last. Only dated
non-duplicates can receive the earliest-available-report marker. Equal dates
use a deterministic ID tie break, not an inferred chronology.

Each sentence in the current `Article.body_text` (headline plus preferred
excerpt/description) receives a zero-based sentence index and one assessment:
`insufficient_tokens` for fewer than four unique normalized tokens;
`lexical_overlap` when the largest token-set Jaccard is at least 0.6;
otherwise `potentially_new`. Eligible candidates are **all** qualifying sentences
in preceding non-duplicate reports, including ones previously marked as overlap.
Sentences from the current report enter the pool only after its assessment.
The first candidate in comparison order wins exact score ties. A positive best
match remains inspectable even below threshold; null means no positive overlap,
or no eligible comparisons (distinguished by status and comparison count).

Assessments include unique-token/comparison counts and the best match's article
ID, sentence index, URL, domain, date, score and temporal relation. Previews are
limited to 320 characters with truncation flags; complete sentences determine
scores. The existing `new_sentences`/`repeated_sentences` fields remain, now
derived from these assessments. Short sentences are no longer called repeated,
same-report repetition cannot masquerade as earlier reporting, and overlapping
intermediate reports are no longer discarded as future comparison candidates.
Near-duplicates remain visible but receive no assessments and supply no evidence.

The API and full UI JSON download carry schema version 1, policy and threshold;
the download adds generation time and includes all rows regardless of selection.
The UI resets invalid report/sentence selections after live edits or deletions,
renders passages as plain text and offers HTTP(S) compared-source links only.
The endpoint retains two SELECTs for a cold existing story, with no model,
network or application writes. Reads reflect current local text, not historical
article versions or an isolated snapshot. Sentence indices can change after edits.

An inverted token index prunes known-zero-overlap candidates. Identical token
sets retain only their earliest passage, since later ones cannot improve a
score or win the tie. Both are exact pruning rules, not approximations. The
comparison count still describes the entire eligible earlier-sentence population,
including collapsed token sets. No earlier eligible population is sampled away.
The service retains unique token sets, their earliest text, token postings and
one best match per assessment, not a matrix of pair scores. Crowded shared-token
populations still have quadratic worst-case sentence-pair work, with token-set
and candidate-ordering costs; retained text/token/posting/assessment storage is
linear in input size. Structural regression checks establish pruning behavior,
not a latency benchmark.
Lexical overlap can miss paraphrases and can match contradictory numbers or
negation; it establishes neither copying nor truth, agreement, contradiction,
ownership independence or complete news coverage. No automatic claim/stance
labels or stored records change.
