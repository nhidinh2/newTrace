# NewsTrace

[![CI](https://github.com/nhidinh2/newTrace/actions/workflows/ci.yml/badge.svg)](https://github.com/nhidinh2/newTrace/actions/workflows/ci.yml)

Real-time news **story** tracker: it ingests AI and technology news, groups the
articles that cover the same event into one evolving story, and answers queries
with summaries where every statement links back to the reporting it came from.

The interesting part is the measurement: **how much can you compress the
embeddings of a live news stream before retrieval quality suffers?** On a
30-day live corpus a 12× smaller index ranked no worse — while returning a
different half of the result set. Run the same sweep against 300 human
relevance judgments and that result reverses: the same 12× index loses 0.19
nDCG@10, with an interval nowhere near zero. **The live corpus was not
measuring compression. It was measuring 23 queries.** Both runs are below.

The interface is a dark reading feed: pick a topic, scroll headlines with each
article's own standfirst underneath, and every card links to the original
report. The diagnostic pages stay one fold away in the sidebar.

| | |
| --- | --- |
| ![Stories](docs/screenshots/stories.png) | ![Story](docs/screenshots/story.png) |
| **Stories** — the feed: standfirst, *independent*-source count, and a link to the original under each headline | **Story** — timeline, earliest report, near-duplicates marked |
| ![Search](docs/screenshots/search.png) | ![Experiments](docs/screenshots/experiments.png) |
| **Search** — every hit carries provenance and a "why this ranked here" line | **Experiments** — full vs. compressed retrieval, from saved metrics |

That story page is the duplicate handling doing real work: nine articles, eight
of them regional syndications of a single wire story, counted as **one**
independent source rather than nine.

The Timeline tab includes daily reporting activity in UTC, with near-duplicates
in a separate series. These are article counts, not independent-source counts.
Undated articles are counted separately and remain in the report list below.

## Quickstart

No API key, no GPU, no network — the demo runs on committed fixtures.

```bash
make setup    # dependencies + .env
make db       # alembic upgrade head
make demo     # ingest fixtures
make ui       # Streamlit on :8501   (make api for the FastAPI service)
```

Every target runs through [`scripts/run.sh`](scripts/run.sh), which uses
[uv](https://docs.astral.sh/uv/) when it is installed and falls back to
`.venv` when it is not, so a checkout without uv still works.

Live ingestion once that works:

```bash
make refresh                                # RSS + GDELT, every topic
make refresh TOPIC=ai_models TIMESPAN=7d    # one topic, wider window
scripts/run.sh newstrace search "AI agent security evaluations" --top-k 10
```

`make refresh` wraps [`scripts/refresh.sh`](scripts/refresh.sh). Both adapters
run with `--refresh` — the HTTP response cache never expires, so that an
experiment can be replayed from disk, and a live pull has to bypass it — each
reports its inserted count, and one adapter failing (a rate-limited GDELT
fetch, typically) does not cost you the other. Feeds and GDELT queries come
from [`configs/topics.live.yaml`](configs/topics.live.yaml): 52 publisher feeds
across 6 topics. `make ui` reads the database per request, so a browser reload
is enough to see the new stories.

A database created before the blocking keys and the full-text index existed
needs one pass to build them:

```bash
make db && make backfill    # SimHash bands, title prefix tokens, FTS5 rows
```

Fill missing full-dimensional embeddings after importing articles without indexing
or changing the encoder, without replaying story assignments or claim extraction:

```bash
scripts/run.sh newstrace backfill-embeddings --dry-run
scripts/run.sh newstrace backfill-embeddings --batch-size 100 --max-articles 1000
# Resume using last_article_id, through_id and fit_version from the JSON report:
scripts/run.sh newstrace backfill-embeddings --after-id 1000 --through-id 2500 --fit-version identity
```

The numbers above illustrate checkpoint fields; use the values returned for your
database. The JSON identifies the **actual** encoder (including automatic hashing
fallback), dimension and preprocessing version. Review those before writing;
`--dry-run` initializes that encoder but never encodes text or writes vectors.
Start the write run from zero after a preview; preview checkpoints only describe
scanning. Only resume a write run with the same database, actual encoder and
preprocessing settings.
If those change, start again without `--after-id`.

Each batch scans at most 400 articles in ID order and commits independently;
`--max-articles` caps scanned articles, including already-present rows. The run
freezes the highest article ID and newest full fit matching the actual model and
dimension (or `identity` if none exists). Later arrivals wait for a fresh run.
`complete` means that ID window was scanned, **not** that every stored vector is
valid. `already_present` includes damaged or stale rows: this command only appends
absent records and never repairs existing vectors. `missing` counts absent rows
encountered; `written` counts committed new rows and stays zero in a preview.
Copies are included. A failed batch rolls back and exits 1 with a JSON checkpoint;
earlier batches remain committed, and retrying is idempotent.

Pause concurrent embedding writers while running. Existing vectors, compressed
fits, claims, story memberships and centroids are preserved; the selected full
fit gains articles, so its population changes. The command does not rebuild
projectors or change serving-model selection. In a mixed-model database, readers
must select the matching model, dimension and fit. No retrieval-quality claim
follows from completing a backfill.

`make help` lists every target; `make check` runs lint, types and tests, which
is also what CI runs on every push, alongside a job that replays this
quickstart offline.

### Explore more stories in search

Enable **One result per story** on the Search page to keep the highest-ranked
report from each stored story. Unclustered reports stay separate. Each result
keeps its source link, excerpt and ranking explanation; **Story details** opens
the complete coverage and timeline. Leave the option off to compare individual
reports as before. Story grouping does not establish source independence.

The same mode is available through the CLI and API:

```bash
scripts/run.sh newstrace search "AI agent security evaluations" --one-per-story --top-k 10
curl -X POST http://localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query":"AI agent security evaluations","one_per_story":true,"top_k":10}'
```

Grouping follows reranking over a larger, bounded candidate pool (100–1,000
reports, depending on the requested result count), so it can return fewer than
the requested results and is not an exhaustive story search. Responses disclose
pool limits and report `collapsed_candidates`, the number of additional
same-story reports omitted across that pool. Existing filters and duplicate
settings still apply. This mode changes presentation, not stored memberships
or the article-level benchmark protocol.

## Results

From [`docs/experiments/live-30d`](docs/experiments/live-30d), a run committed
on 2026-08-24: 3,191 articles ingested from GDELT DOC 2.0 and 36 publisher
feeds across 292 domains, swept over the most recent 30 days (1,120 articles,
23 silver-labelled queries). The live corpus has since roughly doubled — 6,320
articles across 916 domains as of 2026-09-20, after the feed list grew to 52 —
and the sweep has not been re-run against it. The numbers below belong to the
committed run.

| Retrieval | dim | nDCG@10 | Recall@10 | top-10 overlap | mean \|Δcos\| | Index | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full embeddings | 384 | 0.833 | 0.913 | — | — | 1.64 MiB | 0.64 ms |
| Truncated SVD | 32 | 0.875 | 0.913 | 0.49 | 0.154 | 0.14 MiB | 0.09 ms |
| Gaussian RP | 32 | 0.843 | 0.913 | 0.29 | 0.142 | 0.14 MiB | 0.09 ms |
| Sparse RP | 32 | 0.817 | 0.913 | 0.30 | 0.144 | 0.14 MiB | 0.10 ms |
| TF-IDF, lexical | — | 0.874 | 0.913 | 0.34 | — | 1.02 MiB | 0.38 ms |

**92% less embedding memory, 7× faster p95 queries, and not one paired
bootstrap interval that excludes zero** — across all twelve configurations.
SVD@32 beat the baseline on nDCG, but the interval on that difference is
[0.000, 0.112].

That last sentence was always doing more work than it looked like, and
[the benchmark run below](#what-the-benchmark-says) is what it was hiding.

The last two columns are why "no measurable loss" is not the same as
"lossless", and they are the more interesting result. SVD@32 shares only **49%
of its top-10** with the full-dimensional baseline; the random projections
share under a third, at a mean cosine error around 0.15. These indexes are not
returning the same documents slightly re-ordered — they are returning
substantially *different* documents, and scoring the same either way. Whatever
is carrying the ranking here survives distortion that JL would call severe.

The TF-IDF row is the other half of it: a lexical baseline with no embeddings
at all scores 0.874, above the 384-d dense pipeline, sharing 34% of its top-10.
The defensible reading of this run is that **23 silver-labelled queries cannot
separate these representations** — so the compression finding is a claim about
cost, not about quality. Separating them needs a corpus with more paraphrase
and less proper-noun overlap.

Also from this run: a typed graph of 8,367 nodes and 20,518 edges (94% in one
component), and power-iteration PageRank with explicit dangling-node
redistribution — converged on every query, stationary-mass error 9.8e-15, and a
top-10 that does not change between damping 0.5 and 0.95 even as convergence
goes from 28 iterations to 355. Clustering F1, ingestion throughput and 100%
citation coverage on generated summaries are in
[`docs/evaluation.md`](docs/evaluation.md).

### What the benchmark says

23 silver-labelled queries could not separate these representations, which the
run above reports as its own main caveat. SciFact has **300 queries with human
relevance judgments** over 5,183 documents, and the projectors are
corpus-agnostic, so the identical sweep runs there
([`docs/experiments/beir-scifact`](docs/experiments/beir-scifact)):

| Retrieval | dim | nDCG@10 | Recall@10 | top-10 overlap | Index | Δ nDCG vs full (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full embeddings | 384 | 0.648 | 0.788 | — | 7.59 MiB | baseline |
| Truncated SVD | 256 | 0.647 | 0.790 | 0.96 | 5.06 MiB | −0.002 [−0.007, +0.003] |
| Truncated SVD | 128 | 0.619 | 0.770 | 0.81 | 2.53 MiB | −0.030 [−0.046, −0.015] |
| Truncated SVD | 64 | 0.559 | 0.703 | 0.65 | 1.27 MiB | −0.089 [−0.119, −0.061] |
| Truncated SVD | 32 | 0.461 | 0.606 | 0.47 | 0.63 MiB | −0.187 [−0.229, −0.147] |
| Gaussian RP | 32 | 0.321 | 0.451 | 0.22 | 0.63 MiB | −0.327 [−0.374, −0.281] |
| Sparse RP | 32 | 0.283 | 0.401 | 0.20 | 0.63 MiB | −0.365 [−0.413, −0.317] |
| TF-IDF, lexical | — | 0.642 | 0.779 | 0.32 | 12.68 MiB | −0.007 [−0.048, +0.034] |

Every dimension except 256 is worse by an interval that excludes zero. **12×
compression costs 29% of nDCG@10 here**; only 1.5× compression is
indistinguishable from the baseline. Nothing about the geometry changed
between the two runs — the measuring instrument did.

Two things survive the reversal. The top-10 overlap column still shows the
indexes returning substantially different documents (0.47 at SVD@32), so the
geometric claim holds; it is the *quality* claim that does not. And TF-IDF is
still statistically indistinguishable from the dense baseline, on a second
corpus, which is now a pattern rather than a quirk.

### Compression is not the only way to buy the memory

An approximate index buys it by scanning less instead of by shrinking the
vectors, and at matched memory on the live corpus the two are not close
([`docs/experiments/ann-live`](docs/experiments/ann-live)):

| Index | recall@10 vs exact | nDCG@10 | Index memory | p95 |
| --- | ---: | ---: | ---: | ---: |
| Exact, 384-d | 1.00 | 0.487 | 9.26 MiB | 0.65 ms |
| IVF-PQ, 96 subvectors, 16 probes | 0.86 | 0.469 | 1.05 MiB | 6.68 ms |
| Exact SVD@32 | 0.54 | 0.373 | 0.77 MiB | 0.17 ms |
| Exact Gaussian RP@32 | 0.36 | 0.369 | 0.77 MiB | 0.17 ms |

**0.86 against 0.54 recall of the exact top-10, at the same cost.** PQ
discards precision within a preserved geometry; a 32-d projection discards the
geometry. Recall here is measured against the exhaustive scan over the same
vectors, so it needs no judgments — which is exactly why it can separate what
the silver queries cannot.

The latency column is the catch: IVF-PQ is *slower* than the exhaustive scan
at 6,320 vectors, because a BLAS matrix-vector product beats a Python-driven
quantised lookup at this size. At this scale ANN buys memory, not latency.

### Story clustering, on human labels

Clustering had the same problem as retrieval: its only score came from 135
fixture articles labelled for this repository. The production clusterer now
also replays a public news stream with human story labels, the English test
split of Miranda et al. (EMNLP 2018): 8,726 articles in 222 stories, scored
with pairwise F1. Published rows provide reference context; protocol
equivalence has not been verified
([`docs/experiments/cluster-bench`](docs/experiments/cluster-bench)):

| System | pairwise F1 | P | R |
| --- | ---: | ---: | ---: |
| NewsTrace, shipped threshold (0.88) | 10.2 | 99.7 | 5.3 |
| NewsTrace, threshold fitted on dev (0.425) | 92.2 | 97.4 | 87.4 |
| NewsTrace, + time penalty, thresholds 0.35–0.425 | 96.8–96.9 | — | — |
| CluStream, as published | 79.0 | 98.6 | 65.9 |
| Miranda et al., best system, as published | 94.1 | 98.2 | 90.3 |

- **The shipped threshold does not transfer.** It splits 92% of the true
  stories. It was tuned on headline-plus-snippet text; the benchmark carries
  full articles, which tend to score lower cosine for the same event.
- **Refitted, the hand-set blend is level with the published supervised
  system without timestamps (92.7).** Learning the title and entity weights by
  logistic regression on dev pairs does not beat the hand-set 0.2 / 0.1.
- **Time is the signal that helps.** A penalty of 0.22 per day between an
  article and the story's span, fitted on dev, adds 4–7 points at every
  threshold from 0.35 to 0.45.
- **The threshold is the weak point.** Dev F1 is flat from 0.35 to 0.60 while
  test F1 collapses above about 0.47, so dev alone picked 0.55 for the time
  blend and scored 83.8. The band in the table was located by scoring test at
  every threshold, as a diagnostic; claim the 4–7-point difference, not the
  peak.

None of it is shipped. The time penalty is off by default and the live
threshold stays at 0.88, because both depend on text length, and the median
live article is 169 characters. Settling them needs live articles labelled by
story, which is the next step.

Clustering benchmark inputs are validated before encoding: tuned runs reject
shared dev/test document IDs, including beyond any requested stream prefix.
New JSON and Markdown artifacts record file/stream SHA-256 fingerprints and
population counts. Truncated runs omit published reference rows; full local
runs label them as context rather than verified reproductions. See
[the benchmark audit contract](docs/evaluation.md#auditing-the-story-clustering-benchmark).

## Serving the index

The retrieval numbers above are scan times. What a query actually costs is a
different question, and until recently the answer was "mostly not retrieval":
every request rebuilt the index from stored blobs, and the default filter read
every article row to collect ids. On the 6,320-article live corpus, per query:

| Stage | Before | Now | What changed |
| --- | ---: | ---: | --- |
| Collect the filtered id set | 40.5 ms | 2.3 ms | Covering index on `(is_near_duplicate, published_at, topic, source_domain, id)` |
| Materialise the index | 230 ms | 0.5 ms | Process-level cache, extended in place on ingest, re-checked per request with one aggregate query |
| Score and filter | 6.6 ms | 0.13 ms | Normalise once at build; `np.isin` instead of a Python membership loop |
| **Total, warm** | **~280 ms** | **~3 ms** | |

Ingestion moved the same way. Duplicate detection used to compare each
incoming article against a 96-hour window truncated at 2,000 rows — an
arbitrary subset once the corpus outgrew the cap — recomputing a SimHash for
both sides of every pair. It now blocks on SimHash bands and title prefix
tokens held in `article_signatures`: **644 candidates per article to 25, 21 ms
to 1.9 ms, and zero changed verdicts** on a 250-article sample against the
exhaustive scan. Both blocking schemes are complete for the thresholds they
serve, which is why the verdicts can be identical rather than merely similar
(eight 8-bit bands cover any pair within seven flipped bits; the rule accepts
at most five).

Duplicate scoring now applies its candidate cap only after excluding known
copies and reports outside the publication window. This prevents an archive or
syndicated copies from using up the budget ahead of eligible originals. Title
and excerpt scores must each pass their own threshold. If the configured title
threshold is below 0.9 (or a detector's excerpt threshold below 0.92), lookup
includes eligible reports without shared blocking keys. This fallback can cost
more database work. The default 400-candidate cap still limits recall in crowded
eligible pools; the historical sample above is not an exhaustive guarantee.
Existing duplicate labels are preserved. See [the candidate policy](docs/architecture.md)
for window, ranking and threshold details.

BM25 over SQLite's FTS5 is available as `--method bm25`, and is what the
`entity` filter now uses instead of lowercasing every article body in Python.

## How the numbers are kept honest

- **Chronological split, leakage-checked.** Projectors and the clustering
  threshold are fitted on the earliest 60% / next 20% of articles; reported
  numbers come from the last 20%. `ChronologicalSplit.assert_no_leakage()` runs
  before every experiment, so no projector has seen a test-period article.
- **Near-duplicates are excluded from the relevant set.** A syndicated copy is
  not independent coverage, so retrieving one earns no credit. Left in, every
  method scored an identical 0.917 — the task collapses to "find the
  near-identical article", which no representation can fail.
- **Thresholds are tuned on fit+validation only, per backend.** Cosine
  similarity is not comparable across embedding backends, so the threshold is
  stored twice: 0.88 for the sentence-transformer, 0.74 for the deterministic
  hashing fallback that keeps the whole suite runnable with no model download.
- **Every run is traceable.** `IngestionRun` and `EvaluationRun` record the git
  commit, seed, configuration, counts and failures. The HTTP layer keeps a
  content-addressed response cache, so a run replays from disk without
  refetching a publisher.
- **No reputation term anywhere.** Every contributing signal is carried on
  `ScoredHit.signals` and rendered as a "why this ranked here" line. A
  publisher-trust weight would not be explainable or justifiable, so there
  isn't one.

## Running the sweeps

Four harnesses, all reproducible from a committed corpus or a public one:

```bash
make experiment SINCE=30 QUERIES=200     # compression, on the live corpus
make ann SINCE=30                        # approximate retrieval vs exact
make beir DATASET=scifact DOWNLOAD=1     # compression, on human judgments
make cluster-bench DOWNLOAD=1            # story clustering, on human labels
```

`make experiment` refreshes the stored compressed representations, so run it
before `make ann` — the comparison arm reads them, and every row in the ANN
table reports what fraction of the corpus its vectors cover so a stale fit
cannot be mistaken for a quality collapse.

In **Experiments**, shortlist saved configurations by minimum nDCG@10, maximum
index memory and maximum p95 latency. The scatter plot and downloadable CSV
share these inclusive limits; **Only Pareto frontier** hides configurations
dominated on the three measured objectives. Open **Saved uncertainty intervals**
before interpreting a small quality difference. Missing or invalid measurements
have explicit exclusion reasons. Exploring a run never retrains or rewrites it.
`make report` renders the same frontier from saved measurements.

The BEIR and clustering-benchmark downloads are the only networked steps in
this repository, and both are opt-in. `nfcorpus` and `arguana` are the same
flag away; running them would turn one benchmark result into a pattern.

## How it works

```
GDELT + RSS → normalize & dedupe → embed (MiniLM-L6-v2) → project (SVD / RP)
   → online clustering (72h window) → claims & evidence → graph + PageRank
   → FastAPI + Streamlit
```

Python 3.11+, SQLite/SQLAlchemy, FastAPI, Streamlit, sentence-transformers,
NumPy/scikit-learn, NetworkX. CPU-only by default; LLM summaries are optional
and off (`LLM_PROVIDER=none`) — the default summaries are extractive.

## What it does not do

It reports **agreement, provenance, duplication and source diversity**. It is
not a fact checker: it never scores a source's trustworthiness or bias, never
declares a claim true or false, and never treats a syndicated copy as
independent confirmation. Similar wording can mean copying rather than
corroboration, and source counts do not establish truth. Full list in
[`docs/limitations.md`](docs/limitations.md).

## Docs

- [Architecture](docs/architecture.md) — data flow, module map, design decisions
- [Evaluation](docs/evaluation.md) — protocol, metrics, uncertainty, reproduction
- [Limitations](docs/limitations.md) · [Model card](docs/model_card.md)
- [Experiments](docs/experiments) — committed runs on [fixtures](docs/experiments/baseline), [live data](docs/experiments/live-30d), [SciFact](docs/experiments/beir-scifact), [approximate retrieval](docs/experiments/ann-live) and [story clustering on human labels](docs/experiments/cluster-bench)
- [Specification](docs/spec.md) — the original design brief
- Harnesses: [`scripts/run_experiments.py`](scripts/run_experiments.py) (compression),
  [`scripts/run_ann.py`](scripts/run_ann.py) (approximate retrieval),
  [`scripts/run_beir.py`](scripts/run_beir.py) (public benchmark),
  [`scripts/run_cluster_bench.py`](scripts/run_cluster_bench.py) (clustering benchmark)

<details>
<summary><b>Techniques → implementation</b></summary>

| Technique | In NewsTrace | Measured by |
| --- | --- | --- |
| High-dimensional geometry | Cosine-neighbour preservation under compression | Pairwise distortion, top-*k* overlap |
| Singular value decomposition | Truncated SVD of article embeddings | nDCG/Recall vs. memory and latency |
| Random projections | Gaussian and sparse projections | Empirical distortion vs. JL bounds |
| Clustering | Online grouping of same-event articles | Pairwise F1, B-cubed F1 |
| Streaming algorithms | Incremental ingest, dedupe, centroid updates | Throughput, update latency, peak memory |
| Locality-sensitive hashing | SimHash bands + prefix filter for duplicate blocking | Candidates per article, verdict parity vs. full scan |
| Vector quantisation | IVF-PQ approximate index | Recall@10 vs. exact, memory, p95 |
| Random graphs | Article–source–claim–entity graph | Degree distribution, components |
| Random walks | Story-seeded Personalized PageRank | nDCG change vs. cosine-only |
| Markov chains | PageRank as a stationary distribution | Convergence iterations, damping sensitivity |

</details>

### Audit corpus coverage

Open **Health → Corpus coverage** to inspect dated reports, reports outside
stories, missing source domains and detected copies. A stacked source chart
and paged table show where stored coverage comes from, including gaps by domain.
The 10/25/50-source pages sort by report count and then domain; changing page
size resets the page, and a shrinking corpus clamps it to an available page.

`GET /health/coverage?limit=25&offset=0` exposes the same audit. `totals` always
covers the whole stored corpus, including copies; `sources` is the selected
page and `source_group_count` includes an unknown-domain group when needed.
The endpoint is read-only and does not load an embedding model. Limits are
1–200 source groups, with a nonnegative offset.

Counts describe dataset coverage, not news completeness or quality. Reports
without publication dates stay undated even if they have retrieval timestamps.
A story assignment does not establish clustering accuracy. “Not flagged as
copies” does not establish independent reporting, and distinct domains may
share ownership or original material. Source keys are lowercased and trimmed
of surrounding spaces for this view only; blank keys form an unknown group.

### Inspect claim coverage across publishers

Open a story's **Claims → Explore claim coverage** panel to compare recorded
claim evidence across current source domains. Shaded cells count distinct
non-duplicate story articles; multiple passages from one article count once.
Disputed and unclear stances still count as recorded evidence. Filter claims
by zero, one or multiple domains, page through 20 claims and eight domains at a
time, then select a claim to inspect its full stored passages, stances and
report links (ten evidence records per page).

`GET /stories/{id}/claim-coverage` and **Download complete claim evidence map
(JSON)** return the same versioned, sparse map, with all claims, source domains,
nonempty cells and evidence records regardless of UI filters. Domains with no
extracted evidence remain visible. Copies, unknown domains, missing articles and
evidence outside current story membership are excluded from counts but retained
with explicit reasons. Source keys are trimmed and lowercased.

**An empty cell means no eligible recorded evidence.** It does not establish
that a publisher omitted or denied a claim. Extraction/grouping are heuristic
and incomplete; normal automatic claim persistence caps at 40 groups. Counts
do not establish agreement, source ownership independence or truth. Excerpts
and stances are stored records, not newly checked against current article text.
