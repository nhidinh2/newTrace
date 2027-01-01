"""NewsTrace Streamlit interface.

Deliberately diagnostic rather than pretty: source links are always visible and
never hidden behind generated prose.
"""

from __future__ import annotations

import contextlib
import html
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st
from sqlalchemy import func, select

from newstrace import __version__
from newstrace.api.serializers import claim_to_schema
from newstrace.claims.coverage import ClaimCoverage, build_claim_coverage
from newstrace.claims.evidence import load_claims
from newstrace.config import get_llm_settings, get_settings, load_topics
from newstrace.coverage import corpus_coverage
from newstrace.db import create_all, session_scope
from newstrace.evaluation.tradeoffs import TRADEOFF_NOTE, analyze_tradeoffs
from newstrace.ingestion.deduplicate import strip_site_suffix
from newstrace.ingestion.pipeline import latest_run
from newstrace.models import Article, EvaluationRun, IngestionRun, StoryCluster
from newstrace.representations.embedder import detect_device, get_embedder
from newstrace.representations.registry import available_representations
from newstrace.search import SearchFilters, SearchRequest
from newstrace.search import search as run_search
from newstrace.stories import (
    StoryArticles,
    build_story_activity,
    build_timeline,
    list_stories,
    load_story,
)
from newstrace.summarization.extractive import ExtractiveSummarizer
from newstrace.utils import truncate

# Centered, not wide: a single reading column. The inspection tables scroll
# horizontally inside it, which is a fair price for a comfortable measure on
# the pages people actually read.
st.set_page_config(page_title="NewsTrace", layout="centered")

DISCLAIMER = (
    "NewsTrace reports repetition, provenance, duplication and source diversity. "
    "It is **not** a fact checker: it does not judge whether a claim is true or "
    "whether a publisher is reliable. Copied or syndicated articles are never "
    "counted as independent confirmation."
)

# The sidebar carries this one line on every page, with the full disclaimer
# folded behind it, so the reading pages themselves stay free of boilerplate.
SHORT_DISCLAIMER = "Counts corroboration and provenance, never accuracy."


# Card styling. Streamlit has no chip or eyebrow primitive, so the story card is
# rendered as one escaped HTML block; everything here is scoped to ``ns-`` class
# names rather than Streamlit's internal test ids, which change between releases.
CARD_CSS = """
<style>
.ns-eyebrow {
  font-size: 0.72rem; letter-spacing: 0.09em; text-transform: uppercase;
  color: #8F8679; margin-bottom: 0.35rem;
}
.ns-headline {
  font-size: 1.32rem; line-height: 1.3; font-weight: 700;
  letter-spacing: -0.01em; color: #EFE9DD; margin-bottom: 0.7rem;
}
.ns-signal { font-size: 0.92rem; color: #B5AC9E; margin-bottom: 0.55rem; }
.ns-signal b { font-weight: 700; color: #DED7CB; }
.ns-dots { letter-spacing: 0.14em; color: #C9774F; margin-right: 0.45rem; }
.ns-dots .off { color: #332E28; }
.ns-warn { color: #D4805A; font-weight: 600; }
.ns-chips { margin-bottom: 0.5rem; line-height: 2.1; }
.ns-chip {
  border: 1px solid #332E28; background: #1C1917; border-radius: 3px;
  padding: 0.16rem 0.46rem; margin-right: 0.3rem; font-size: 0.78rem; color: #A89F90;
  white-space: nowrap;
}
.ns-summary {
  font-size: 1rem; line-height: 1.55; color: #C9C1B2;
  margin-bottom: 0.7rem;
}
.ns-read {
  font-size: 0.9rem; font-weight: 600; color: #D99A6C !important;
  text-decoration: none !important; border-bottom: 1px solid #54402F;
}
.ns-read:hover { color: #E8B48A !important; border-bottom-color: #D99A6C; }
</style>
"""

MAX_DOTS = 8


@st.cache_resource
def _init() -> bool:
    create_all()
    return True


def fmt_time(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%d %H:%M UTC") if value else "unknown time"


# Internal keys are snake_case; nothing in the interface should be. Columns and
# metrics are mapped explicitly rather than guessed at, because a generic
# prettifier turns "ndcg_at_10" into "Ndcg At 10".
COLUMN_LABELS = {
    **{
        f"ci_{metric}{delta}_{stat}": f"{label}{comparison} · {stat_label}"
        for metric, label in (
            ("ndcg_at_10", "nDCG at 10"),
            ("recall_at_10", "Recall at 10"),
            ("mrr", "MRR"),
            ("topk_overlap_at_10", "Top-k overlap at 10"),
        )
        for delta, comparison in (("", ""), ("_delta", " delta vs Full"))
        for stat, stat_label in (("mean", "mean"), ("lo", "CI lower"), ("hi", "CI upper"))
    },
    "article_id": "Article",
    "articles": "Articles",
    "artifact_path": "Artifact",
    "dimension": "Dimension",
    "distortion_mean_abs_cosine_error": "Mean absolute cosine error",
    "domain": "Source",
    "duplicate_of": "Copy of",
    "duplicates": "Duplicates",
    "failures": "Failures",
    "feeds": "Feeds",
    "fetched": "Fetched",
    "fit_version": "Fit version",
    "frontier": "Pareto frontier",
    "gdelt_query": "GDELT query",
    "id": "Run",
    "inserted": "Inserted",
    "kind": "Kind",
    "method": "Method",
    "model_name": "Model",
    "near_duplicate": "Near-duplicate",
    "published": "Published",
    "retrieval_ndcg_at_10": "nDCG at 10",
    "retrieval_recall_at_10": "Recall at 10",
    "retrieval_topk_overlap_at_10": "Top-k overlap at 10",
    "source": "Source",
    "started": "Started",
    "status": "Status",
    "system_index_memory_mib": "Index memory (MiB)",
    "system_p95_query_latency_ms": "p95 latency (ms)",
    "title": "Title",
    "topic": "Topic",
    "url": "Link",
}


def column_config(frame: pd.DataFrame) -> dict[str, object]:
    """Readable headers, and links rendered as links rather than raw URLs."""
    config: dict[str, object] = {}
    for column in frame.columns:
        label = COLUMN_LABELS.get(str(column), str(column).replace("_", " ").capitalize())
        if str(column) in {"url", "link"}:
            config[column] = st.column_config.LinkColumn(label, display_text="open")
        else:
            config[column] = st.column_config.Column(label)
    return config


METHOD_LABELS = {
    "bm25": "BM25 (lexical)",
    "full": "Full",
    "gaussian_rp": "Gaussian RP",
    "sparse_rp": "Sparse RP",
    "svd": "SVD",
    "tfidf": "TF-IDF",
}


def method_label(method: str) -> str:
    """Readable name for a representation method."""
    return METHOD_LABELS.get(method, method.replace("_", " "))


def headline(title: str) -> str:
    """A story title without the publisher's masthead tacked on the end."""
    return strip_site_suffix(title)


def topic_label(key: str | None) -> str:
    """The configured display name for a topic key, never the raw key."""
    if not key:
        return "No topic"
    topic = load_topics().get(key)
    return topic.label() if topic else key.replace("_", " ").capitalize()


def fmt_date_short(value: datetime | None) -> str:
    return value.strftime("%d %b %Y").lstrip("0") if value else "undated"


def dots(count: int, cap: int = MAX_DOTS) -> str:
    """A filled/empty dot run for ``count``, so diversity reads pre-attentively."""
    filled = min(count, cap)
    markup = "●" * filled + f'<span class="off">{"●" * (cap - filled)}</span>'
    # The overflow marker stays inside the span: outside it, the run's trailing
    # margin falls before the "+" and it reads as part of the count ("+9").
    return f'<span class="ns-dots">{markup}{"+" if count > cap else ""}</span>'


def chips(values: list[str], cap: int = 6) -> str:
    shown = [f'<span class="ns-chip">{html.escape(v)}</span>' for v in values[:cap]]
    if len(values) > cap:
        shown.append(f'<span class="ns-chip">+{len(values) - cap} more</span>')
    return f'<div class="ns-chips">{"".join(shown)}</div>'


def standfirst(article: Article) -> str:
    """The article's own summary text, if it reads like prose.

    Returns an empty string for feeds that put metadata where the standfirst
    belongs: bare URLs, "Comments URL: … Points: 9" dumps, or a repeat of the
    headline.
    """
    text = " ".join((article.excerpt or article.description or "").split())
    if len(text) < 40 or "http://" in text or "https://" in text:
        return ""
    if text.rstrip(".!?") == article.title.strip().rstrip(".!?"):
        return ""
    return truncate(text, 360)


WINDOWS = {"24 hours": 24, "3 days": 72, "7 days": 24 * 7, "30 days": 24 * 30, "All time": 0}


def page_top_stories() -> None:
    st.header("Stories")
    with session_scope() as session:
        keys = list(load_topics())
        # Topics as pills: there are six of them, and a pill row shows every
        # choice at once where a select box hides five of the six.
        chosen = st.pills(
            "Topic", ["All topics", *keys], format_func=topic_label, default="All topics"
        )
        topic = None if chosen in (None, "All topics") else chosen
        window = st.segmented_control("Published within", list(WINDOWS), default="All time")
        with st.popover("More filters"):
            limit = st.slider("Stories to show", 5, 60, 30)
            min_articles = st.slider("Minimum articles per story", 1, 6, 1)
        hours = WINDOWS.get(window or "All time", 0)
        start = datetime.now(UTC) - timedelta(hours=hours) if hours else None

        stories = list_stories(
            session,
            topic=topic,
            limit=limit,
            min_articles=min_articles,
            start_time=start,
        )
        if not stories:
            st.info("No stories yet. Run `make demo` to ingest the committed fixtures.")
            return
        for story in stories:
            bundle = load_story(session, story.id)
            if bundle is None:
                continue
            with st.container(border=True):
                sources = bundle.independent_domains
                near_dupes = len(bundle.duplicates)
                # The summary under the headline is a report's own standfirst,
                # never generated prose, and the read link opens that same
                # article: what you read here is what you open. Independent
                # articles are preferred, but a syndicated copy's standfirst
                # beats none at all - some feeds ship link dumps ("Article
                # URL: … Points: 9") instead of a standfirst, and GDELT rows
                # carry no text. A story with no readable prose anywhere keeps
                # a headline-only card linking its earliest report.
                independents = bundle.sorted_by_time()
                everything = bundle.sorted_by_time(include_duplicates=True)
                candidates = [*independents, *(a for a in everything if a.is_near_duplicate)]
                lead = next((a for a in candidates if standfirst(a)), None)
                summary = standfirst(lead) if lead else ""
                if lead is None:
                    lead = independents[0] if independents else None
                # Independent sources is the number the tool exists to report, so
                # it carries the dots and the bold; everything else is secondary.
                dupe_note = (
                    f' · <span class="ns-warn">{near_dupes} near-duplicate'
                    f"{'' if near_dupes == 1 else 's'}</span>"
                    if near_dupes
                    else " · no near-duplicates"
                )
                summary_html = (
                    f'<div class="ns-summary">{html.escape(summary)}</div>' if summary else ""
                )
                read_link = (
                    f'<div><a class="ns-read" href="{html.escape(lead.url)}" target="_blank" '
                    f'rel="noopener">Read at {html.escape(lead.source_domain)}&thinsp;↗</a></div>'
                    if lead
                    else ""
                )
                st.markdown(
                    f'<div class="ns-eyebrow">{html.escape(topic_label(story.topic))}'
                    f" &nbsp;·&nbsp; {fmt_date_short(story.last_published_at)}</div>"
                    f'<div class="ns-headline">{html.escape(headline(story.display_title))}</div>'
                    f"{summary_html}"
                    f'<div class="ns-signal">{dots(len(sources))}'
                    f"<b>{len(sources)}</b> independent source"
                    f"{'' if len(sources) == 1 else 's'}"
                    f" · {story.article_count} article"
                    f"{'' if story.article_count == 1 else 's'}{dupe_note}</div>"
                    f"{read_link}",
                    unsafe_allow_html=True,
                )
                if st.button("Story details", key=f"open-{story.id}"):
                    # ``story_id`` is the story page's select box key, so writing
                    # it here is what preselects the story once that page runs.
                    st.session_state["story_id"] = story.id
                    st.switch_page(STORY_PAGE)


def render_story_activity(bundle: StoryArticles) -> None:
    """A compact view of publication volume before the individual reports."""
    activity = build_story_activity(bundle)
    st.markdown("#### Reporting activity")
    if activity.days:
        frame = pd.DataFrame(
            [
                {
                    "Publication day (UTC)": day.day.isoformat(),
                    "UTC day": day.day.isoformat(),
                    "Non-duplicate reports": day.report_count,
                    "Near-duplicates": day.duplicate_count,
                }
                for day in activity.days
            ]
        )
        st.vega_lite_chart(
            frame,
            {
                "height": 280,
                "mark": "bar",
                "transform": [
                    {
                        "fold": ["Non-duplicate reports", "Near-duplicates"],
                        "as": ["Report type", "Articles"],
                    }
                ],
                "encoding": {
                    "x": {
                        "field": "Publication day (UTC)",
                        "title": "Publication day (UTC)",
                        "type": "temporal",
                        "timeUnit": "utcyearmonthdate",
                        "scale": {"type": "utc"},
                        "axis": {"format": "%d %b", "tickMinStep": 86400000},
                    },
                    "y": {
                        "field": "Articles",
                        "type": "quantitative",
                        "axis": {"tickMinStep": 1},
                    },
                    "color": {
                        "field": "Report type",
                        "type": "nominal",
                        "scale": {
                            "domain": ["Non-duplicate reports", "Near-duplicates"],
                            "range": ["#C9774F", "#8F8679"],
                        },
                        "legend": {"orient": "bottom", "title": None},
                    },
                    "tooltip": [
                        {"field": "UTC day", "type": "nominal"},
                        {"field": "Report type", "type": "nominal"},
                        {"field": "Articles", "type": "quantitative"},
                    ],
                },
            },
            width="stretch",
        )
    else:
        st.info("No publication dates available for this story.")
    st.caption(
        "Daily article counts, not independent-source counts; near-duplicates shown separately."
    )
    undated = activity.undated_report_count + activity.undated_duplicate_count
    if undated:
        st.caption(
            f"Undated articles excluded from chart: non-duplicate reports "
            f"{activity.undated_report_count}, near-duplicates {activity.undated_duplicate_count}. "
            "These articles remain available below."
        )


def page_story_detail() -> None:
    st.header("Story")
    # Deep links are user input. Parse once, before either a database lookup or
    # picker selection, and keep IDs within SQLite's signed integer range.
    try:
        requested_id = int(query_param("story"))
    except ValueError:
        requested_id = None
    if requested_id is not None and not 0 < requested_id <= 2**63 - 1:
        requested_id = None
    with session_scope() as session:
        # Newest first, and capped: the picker is for getting back to something
        # you were reading, not for scrolling four thousand rows.
        recent = session.execute(
            select(StoryCluster)
            .order_by(StoryCluster.last_published_at.desc().nulls_last(), StoryCluster.id.desc())
            .limit(200)
        ).scalars()
        headlines = {s.id: s.display_title for s in recent}
        # A story reached by link or by the Stories page may be older than the
        # cap, so it is added rather than silently swapped for another story.
        held = st.session_state.get("story_id")
        for candidate in (held, requested_id):
            if isinstance(candidate, int) and candidate and candidate not in headlines:
                story = session.get(StoryCluster, candidate)
                if story is not None:
                    headlines[story.id] = story.display_title
        ids = list(headlines)
        if not ids:
            st.info("No stories yet. Run `make demo` first.")
            return
        from_url = requested_id if requested_id in ids else None
        # ``?story=`` is written back on every render, so it only wins when it
        # changes; otherwise it would override the story the "Open story" button
        # just selected. The selectbox is keyed on ``story_id`` so that widget
        # state and the button write to the same place.
        if from_url is not None and from_url != st.session_state.get("_story_from_url"):
            st.session_state["story_id"] = from_url
        if st.session_state.get("story_id") not in ids:
            st.session_state["story_id"] = ids[0]
        story_id = st.selectbox(
            "Story",
            ids,
            key="story_id",
            format_func=lambda i: truncate(headline(headlines.get(i, str(i))), 90),
        )
        set_query_param("story", str(story_id))
        st.session_state["_story_from_url"] = story_id
        bundle = load_story(session, story_id)
        if bundle is None:
            st.error("Story not found.")
            return

        sources = bundle.independent_domains
        near_dupes = len(bundle.duplicates)
        dupe_note = (
            f' · <span class="ns-warn">{near_dupes} near-duplicate'
            f"{'' if near_dupes == 1 else 's'} not counted as confirmation</span>"
            if near_dupes
            else " · no near-duplicates"
        )
        st.markdown(
            f'<div class="ns-eyebrow">{html.escape(topic_label(bundle.story.topic))}'
            f" &nbsp;·&nbsp; {fmt_date_short(bundle.story.last_published_at)}</div>"
            f'<div class="ns-headline">{html.escape(headline(bundle.story.display_title))}</div>'
            f'<div class="ns-signal">{dots(len(sources))}'
            f"<b>{len(sources)}</b> independent source"
            f"{'' if len(sources) == 1 else 's'}"
            f" · {len(bundle.articles)} article"
            f"{'' if len(bundle.articles) == 1 else 's'}{dupe_note}</div>"
            f"{chips(sources, cap=10)}",
            unsafe_allow_html=True,
        )

        tab_timeline, tab_summary, tab_claims, tab_sources = st.tabs(
            ["Timeline", "Grounded summary", "Claims", "Sources"]
        )

        with tab_timeline:
            render_story_activity(bundle)
            st.caption(
                "Ordering reflects publication timestamps in this dataset only. The earliest "
                "available report is not proof of who reported a claim first."
            )
            for entry in build_timeline(bundle):
                label = f"{fmt_time(entry.published_at)} — {entry.article.source_domain}"
                if entry.is_first_report:
                    label += "  ⟵ earliest available report"
                if entry.is_near_duplicate:
                    label += "  (near-duplicate, not counted as independent)"
                with st.expander(label, expanded=entry.is_first_report):
                    st.markdown(f"**{entry.article.title}**")
                    st.markdown(f"[{entry.article.url}]({entry.article.url})")
                    if entry.new_sentences:
                        st.markdown("**Potentially new in this report**")
                        for sentence in entry.new_sentences:
                            st.markdown(f"- {sentence}")
                    if entry.repeated_sentences:
                        st.markdown("**Already reported**")
                        for sentence in entry.repeated_sentences[:3]:
                            st.markdown(f"- {sentence}")

        with tab_summary:
            summary = ExtractiveSummarizer(session).summarize_bundle(bundle)
            index = summary.evidence_index()
            st.caption(
                f"Method: {summary.method.replace('_', ' ')} · "
                f"every statement cited: {summary.citation_coverage():.0%}"
            )
            sections = {
                "new_developments": "New developments",
                "repeated_reporting": "Repeated across independent sources",
                "single_source_claims": "Single-source claims",
                "disagreements_or_uncertainty": "Disagreements or uncertainty",
            }
            for key, heading in sections.items():
                items = [s for s in summary.statements if s.section.value == key]
                if not items:
                    continue
                st.markdown(f"### {heading}")
                for statement in items:
                    st.markdown(f"- {statement.text}")
                    for eid in statement.evidence_ids:
                        ev = index[eid]
                        flag = " *(near-duplicate)*" if ev.is_near_duplicate else ""
                        st.caption(
                            f"    ↳ {ev.source_domain} · {fmt_time(ev.published_at)} · "
                            f"[link]({ev.url}){flag}"
                        )
            for note in summary.notes:
                st.info(note)

        with tab_claims:
            claims = load_claims(session, story_id)
            with st.expander("Explore claim coverage", expanded=True):
                render_claim_coverage(build_claim_coverage(bundle, claims))
            if not claims:
                st.info("No claims extracted for this story.")
            for claim, evidence in claims[:30]:
                view = claim_to_schema(claim, evidence)
                independent = view.independent_domain_count
                status = {
                    "repeated": "Repeated",
                    "single_source": "Single source",
                    "unclear": "Disputed or unclear",
                }[view.status]
                with st.expander(f"{status} — {truncate(claim.normalized_claim, 110)}"):
                    st.caption(
                        f"Extraction: {claim.extraction_method.replace('_', ' ')} · "
                        f"confidence {claim.confidence:.2f} · "
                        f"{independent} independent source"
                        f"{'' if independent == 1 else 's'}"
                    )
                    for ev in view.evidence:
                        dup = " *(near-duplicate)*" if ev.is_near_duplicate else ""
                        st.markdown(
                            f"- **{ev.source_domain}** ({ev.stance}){dup}: {ev.excerpt}  \n"
                            f"  [{ev.url}]({ev.url})"
                        )

        with tab_sources:
            by_id = {a.id: a for a in bundle.articles}
            rows = [
                {
                    "domain": a.source_domain,
                    "published": fmt_time(a.published_at),
                    "near_duplicate": bool(a.is_near_duplicate),
                    # The domain it copies says more than the article's row id.
                    "duplicate_of": (
                        by_id[a.duplicate_of_article_id].source_domain
                        if a.duplicate_of_article_id in by_id
                        else ""
                    ),
                    "title": a.title,
                    "url": a.url,
                }
                for a in bundle.sorted_by_time(include_duplicates=True)
            ]
            frame = pd.DataFrame(rows)
            st.dataframe(frame, width="stretch", column_config=column_config(frame))


def _coverage_page(total: int, size: int, key: str, label: str) -> int:
    pages = max(1, (total + size - 1) // size)
    if not 1 <= st.session_state.get(key, 1) <= pages:
        st.session_state[key] = 1
    if pages == 1:
        st.session_state[key] = 1
        return 0
    page = st.number_input(label, min_value=1, max_value=pages, value=1, step=1, key=key)
    return (int(page) - 1) * size


def render_claim_coverage(coverage: ClaimCoverage) -> None:
    """A bounded viewport over a complete sparse evidence map."""
    st.markdown("#### Recorded claim evidence map")
    columns = st.columns(3)
    columns[0].metric("Stored claims", len(coverage.claims))
    columns[1].metric("Eligible source domains", len(coverage.sources))
    columns[2].metric("Excluded evidence records", sum(coverage.excluded_evidence_counts.values()))
    st.caption(
        "Counts stored evidence in current non-duplicate reports, including disputed stances. "
        "— means no eligible recorded evidence; it does not show publisher silence or agreement."
    )
    with st.expander("What the map counts"):
        st.caption(coverage.note)
        if coverage.excluded_evidence_counts:
            st.caption(
                "Excluded evidence: "
                + " · ".join(
                    f"{key.replace('_', ' ')}: {value}"
                    for key, value in coverage.excluded_evidence_counts.items()
                )
            )
    st.caption(
        f"Current story: {coverage.member_article_count} articles · "
        f"{coverage.duplicate_member_count} flagged copies · "
        f"{coverage.unknown_domain_member_count} non-duplicate articles without a domain."
    )
    prefix = f"claim_coverage_{coverage.story_id}"
    st.download_button(
        "Download complete claim evidence map (JSON)",
        data=coverage.model_dump_json(indent=2),
        file_name=f"story-{coverage.story_id}-claim-coverage.json",
        mime="application/json",
        key=f"{prefix}_download",
    )
    if not coverage.claims:
        st.info("No stored claims to map for this story.")
        return
    choice = st.selectbox(
        "Show claims with recorded evidence from",
        ["All domain counts", "Zero domains", "One domain", "Multiple domains"],
        key=f"{prefix}_filter",
    )
    claims = [
        row
        for row in coverage.claims
        if choice == "All domain counts"
        or (choice == "Zero domains" and row.domain_count == 0)
        or (choice == "One domain" and row.domain_count == 1)
        or (choice == "Multiple domains" and row.domain_count > 1)
    ]
    signature = (choice, tuple(row.claim_id for row in claims))
    if st.session_state.get(f"{prefix}_population") != signature:
        st.session_state[f"{prefix}_claims_page"] = 1
        st.session_state[f"{prefix}_population"] = signature
    if not claims:
        st.info("No claims match this domain-count filter.")
        return
    start = _coverage_page(len(claims), 20, f"{prefix}_claims_page", "Claim map page")
    shown = claims[start : start + 20]
    domains = [source.domain for source in coverage.sources]
    source_start = _coverage_page(len(domains), 8, f"{prefix}_sources_page", "Source map page")
    shown_domains = domains[source_start : source_start + 8]
    rows = []
    for row in shown:
        cells = {cell.domain: cell.article_count for cell in row.cells}
        rows.append(
            {
                "Claim": f"#{row.claim_id} · {truncate(row.text, 100)}",
                "Domains (all)": row.domain_count,
                **{f"Source · {d}": str(cells[d]) if d in cells else "—" for d in shown_domains},
            }
        )
    frame = pd.DataFrame(rows)
    styled = frame.style.map(
        lambda value: (
            "background-color: #2D3F4D; color: #E6EDF2"
            if value != "—"
            else "background-color: #1C1917; color: #8F8679"
        ),
        subset=[f"Source · {d}" for d in shown_domains],
    )
    st.dataframe(styled, hide_index=True, width="stretch")
    st.caption(
        f"Claims {start + 1}–{start + len(shown)} of {len(claims)} matching "
        f"({len(coverage.claims)} total); domains {source_start + 1 if domains else 0}–"
        f"{source_start + len(shown_domains)} of {len(domains)}. "
        "Numbers = distinct eligible articles; — = no eligible recorded evidence. "
        "Rows with fewer domains appear first; domain counts include every source page."
    )
    by_id = {row.claim_id: row for row in shown}
    selected_key = f"{prefix}_claim"
    if st.session_state.get(selected_key) not in by_id:
        st.session_state[selected_key] = shown[0].claim_id
    selected = st.selectbox(
        "Inspect mapped claim",
        list(by_id),
        format_func=lambda value: f"#{value} · {truncate(by_id[value].text, 100)}",
        key=selected_key,
    )
    claim = by_id[selected]
    st.text(claim.text)
    if not claim.evidence:
        st.info("This stored claim has no evidence records.")
        return
    evidence_start = _coverage_page(
        len(claim.evidence), 10, f"{prefix}_{selected}_evidence_page", "Evidence page"
    )
    for evidence in claim.evidence[evidence_start : evidence_start + 10]:
        with st.expander(
            f"Evidence #{evidence.evidence_id} · {evidence.domain or 'unknown domain'} · "
            f"{evidence.eligibility.replace('_', ' ')}"
        ):
            st.caption(
                f"Article #{evidence.article_id} · stored stance: {evidence.stance} · "
                f"{fmt_time(evidence.published_at)}"
            )
            st.text(evidence.title)
            st.text(evidence.excerpt or "(Empty stored excerpt)")
            with contextlib.suppress(ValueError):
                parsed = urlsplit(evidence.url)
                if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
                    st.link_button("Open report", evidence.url)
    st.caption(
        f"Evidence {evidence_start + 1}–{min(evidence_start + 10, len(claim.evidence))} "
        f"of {len(claim.evidence)}; includes excluded records. "
        "Download contains all claims, sources and full stored excerpts regardless of filters."
    )


def page_search() -> None:
    st.header("Search")
    with session_scope() as session:
        query = st.text_input(
            "Query",
            value=query_param("q") or "What changed today regarding new AI regulations?",
        )
        left, right = st.columns([3, 1])
        keys = list(load_topics())
        chosen = left.selectbox(
            "Topic", ["All topics", *keys], format_func=topic_label, label_visibility="collapsed"
        )
        topic = None if chosen == "All topics" else chosen
        top_k = right.number_input("Results", min_value=1, max_value=30, value=10)
        one_per_story = st.checkbox(
            "One result per story",
            value=False,
            help="Keep the highest-ranked report from each story after reranking. "
            "Unclustered reports stay separate. Grouping does not establish source independence.",
        )

        # Everything below changes how retrieval runs rather than what you are
        # asking for, and the experiment dashboard is where it is compared.
        with st.popover("Retrieval settings"):
            reps = available_representations(session)
            methods = [
                "full",
                "bm25",
                "tfidf",
                *sorted({str(r["method"]) for r in reps if r["method"] != "full"}),
            ]
            method = st.selectbox("Method", methods, format_func=method_label)
            dims = sorted({int(r["dimension"]) for r in reps if r["method"] == method})
            dimension = (
                st.selectbox("Dimension", dims)
                if dims and method not in ("full", "bm25", "tfidf")
                else None
            )
            domain = st.text_input("Limit to source domain", value="")
            pagerank = st.checkbox("Rerank with PageRank", value=False)
            include_dupes = st.checkbox("Include near-duplicates", value=False)

        if st.button("Search", type="primary") or query:
            request = SearchRequest(
                query=query,
                filters=SearchFilters(
                    topic=topic,
                    source_domain=domain or None,
                    include_duplicates=include_dupes,
                ),
                method=method,
                dimension=dimension,
                rerank_with_pagerank=pagerank,
                top_k=top_k,
                one_per_story=one_per_story,
            )
            response = run_search(session, request)
            st.caption(
                f"{len(response.items)} results · {response.method.replace('_', ' ')} · "
                f"{response.took_ms:.1f} ms · {response.candidates_considered} candidates"
            )
            if response.one_per_story:
                st.caption(
                    f"{response.collapsed_candidates} additional reports grouped in the candidate "
                    "pool · Unclustered reports stay separate · Story grouping does not "
                    "establish source independence."
                )
            for note in response.notes:
                st.warning(note)
            if not response.items:
                st.info("No results. Try another query or broaden the filters.")
            for item in response.items:
                with st.container(border=True):
                    st.markdown(f"**{item.article.title}**")
                    st.markdown(
                        f"{item.article.source_domain} · {fmt_time(item.article.published_at)} · "
                        f"[{item.article.url}]({item.article.url})"
                    )
                    st.markdown(f"> {item.excerpt}")
                    st.caption(f"Why this ranked here — {item.explanation}")
                    if item.story_id:
                        st.caption(f"Part of story {item.story_id}")
                        if st.button("Story details", key=f"search-story-{item.article.id}"):
                            st.session_state["story_id"] = item.story_id
                            st.switch_page(STORY_PAGE)
                    else:
                        st.caption("Unclustered report")


def page_topics() -> None:
    st.header("Topics")
    st.caption("Read-only here. Edit configs/topics.live.yaml and ingest again to change it.")
    with session_scope() as session:
        counts = dict(
            session.execute(
                select(Article.topic, func.count(Article.id)).group_by(Article.topic)
            ).all()
        )
        rows = [
            {
                "topic": topic.label(),
                "feeds": len(topic.feeds),
                "articles": counts.get(key, 0),
                "gdelt_query": topic.gdelt_query or "RSS only",
            }
            for key, topic in load_topics().items()
        ]
    frame = pd.DataFrame(rows)
    st.dataframe(frame, width="stretch", hide_index=True, column_config=column_config(frame))


def experiment_tradeoffs(rows: list[dict[str, object]], run_key: str) -> None:
    """Explore one run's measured means; never rerun or rewrite the experiment."""
    st.subheader("Find a configuration within your budget")
    st.caption(
        "Compare observed means within this saved run. Frontier membership does not establish "
        "statistical superiority; inspect the saved uncertainty intervals before choosing."
    )
    with st.expander("How the frontier is calculated"):
        st.write(TRADEOFF_NOTE)
    analysis = analyze_tradeoffs(rows)
    if analysis.excluded:
        with st.expander(f"Excluded measurements ({len(analysis.excluded)})"):
            for excluded in analysis.excluded:
                st.write(f"Result row {excluded.row}: {excluded.reason}.")
    if not analysis.points:
        st.info("No configurations have complete, valid quality and positive cost measurements.")
        return

    # Run-specific keys prevent a previous run's limits from silently carrying over.
    minimum = st.number_input(
        "Minimum nDCG at 10",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.01,
        key=f"quality:{run_key}",
    )
    costs = st.columns(2)
    memory = costs[0].number_input(
        "Maximum index memory (MiB)",
        min_value=0.0,
        value=max(p.memory_mib for p in analysis.points),
        format="%.6f",
        key=f"memory:{run_key}",
    )
    latency = costs[1].number_input(
        "Maximum p95 latency (ms)",
        min_value=0.0,
        value=max(p.latency_ms for p in analysis.points),
        format="%.6f",
        key=f"latency:{run_key}",
    )
    frontier_only = st.checkbox("Only Pareto frontier", value=True, key=f"frontier:{run_key}")
    selected = analysis.shortlist(
        min_quality=minimum,
        max_memory_mib=memory,
        max_latency_ms=latency,
        frontier_only=frontier_only,
    )
    st.caption(
        f"{len(selected)} matching configurations · {len(analysis.points)} comparable · "
        f"{len(analysis.excluded)} excluded"
    )
    if not selected:
        st.info("No configurations match these budgets. Try relaxing a limit.")
        return

    frame = pd.DataFrame(p.as_dict() for p in selected)
    frame["method"] = frame["method"].map(method_label)
    axis = st.selectbox(
        "Compare quality against",
        ["Index memory (MiB)", "p95 latency (ms)"],
        key=f"axis:{run_key}",
    )
    x_key = (
        "system_index_memory_mib" if axis == "Index memory (MiB)" else "system_p95_query_latency_ms"
    )
    # Nominal identity avoids visually joining distinct configurations with lines.
    chart = frame.rename(columns=COLUMN_LABELS).copy()
    chart["Configuration"] = [
        f"Row {p.row}: {method_label(p.method)} · d={p.dimension}" for p in selected
    ]
    chart["Status"] = ["Frontier" if p.frontier else "Dominated" for p in selected]
    st.vega_lite_chart(
        chart,
        {
            "mark": {"type": "point", "filled": True, "size": 100},
            "encoding": {
                "x": {"field": COLUMN_LABELS[x_key], "type": "quantitative"},
                "y": {"field": "nDCG at 10", "type": "quantitative", "scale": {"domain": [0, 1]}},
                "color": {"field": "Method", "type": "nominal"},
                "shape": {"field": "Status", "type": "nominal"},
                "tooltip": [
                    {"field": "Configuration", "type": "nominal"},
                    {"field": "nDCG at 10", "type": "quantitative"},
                    {"field": "Index memory (MiB)", "type": "quantitative"},
                    {"field": "p95 latency (ms)", "type": "quantitative"},
                    {"field": "Status", "type": "nominal"},
                ],
            },
        },
        width="stretch",
    )
    st.dataframe(frame, width="stretch", hide_index=True, column_config=column_config(frame))
    st.download_button(
        "Download shortlist (CSV)",
        frame.to_csv(index=False),
        "newstrace-shortlist.csv",
        mime="text/csv",
        key=f"download:{run_key}",
    )
    st.caption("Result row identifies the original measurement in this run's metrics.json.")


def page_experiments() -> None:
    st.header("Experiments")
    settings = get_settings()
    root = settings.resolve(settings.artifacts_dir) / "experiments"
    runs = sorted((p for p in root.glob("*") if (p / "metrics.json").exists()), reverse=True)
    if not runs:
        st.info("No experiments yet. Run `make experiment`.")
        return
    choice = st.selectbox("Experiment", runs, format_func=lambda p: p.name)
    metrics = json.loads((Path(choice) / "metrics.json").read_text(encoding="utf-8"))

    split = metrics.get("split", {})
    cols = st.columns(3)
    cols[0].metric("Articles", metrics.get("article_count", 0))
    cols[1].metric("Queries", metrics.get("query_count", 0))
    cols[2].metric("Test articles", split.get("test_count", 0))
    st.caption(f"Judgment source: {metrics.get('judgment_source', '—')}")

    rows = metrics.get("results", [])
    if rows:
        experiment_tradeoffs(rows, str(choice))
        with st.expander("Saved uncertainty intervals"):
            uncertainty = pd.DataFrame(rows)
            keys = [
                c
                for c in uncertainty.columns
                if c in ("method", "dimension", "retrieval_ndcg_at_10") or c.startswith("ci_")
            ]
            if any(c.startswith("ci_") for c in keys):
                if "method" in uncertainty:
                    uncertainty["method"] = uncertainty["method"].map(method_label)
                st.dataframe(
                    uncertainty[keys],
                    width="stretch",
                    hide_index=True,
                    column_config=column_config(uncertainty[keys]),
                )
            else:
                st.info("No uncertainty intervals were saved for this run.")
        frame = pd.DataFrame(rows)
        st.subheader("Quality versus cost")
        shown = frame[
            [
                c
                for c in [
                    "method",
                    "dimension",
                    "retrieval_recall_at_10",
                    "retrieval_ndcg_at_10",
                    "retrieval_topk_overlap_at_10",
                    "system_index_memory_mib",
                    "system_p95_query_latency_ms",
                    "distortion_mean_abs_cosine_error",
                ]
                if c in frame.columns
            ]
        ]
        shown = shown.copy()
        if "method" in shown.columns:
            shown["method"] = shown["method"].map(method_label)
        st.dataframe(shown, width="stretch", hide_index=True, column_config=column_config(shown))
        for filename, caption in (
            ("quality_vs_dimension.png", "Quality versus dimension"),
            ("quality_vs_memory.png", "Quality versus index memory"),
            ("quality_vs_latency.png", "Quality versus p95 latency"),
        ):
            path = Path(choice) / filename
            if path.exists():
                st.image(str(path), caption=caption)

    pagerank = metrics.get("pagerank")
    if pagerank:
        st.subheader("Graph reranking")
        st.json(
            {
                k: v
                for k, v in pagerank.items()
                if k in ("retrieval", "mean_iterations", "converged_fraction", "max_abs_mass_error")
            }
        )
        st.dataframe(pd.DataFrame(pagerank.get("damping_sensitivity", [])), width="stretch")

    report = Path(choice) / "report.md"
    if report.exists():
        with st.expander("Written report"):
            st.markdown(report.read_text(encoding="utf-8"))


def render_corpus_coverage(session) -> None:
    st.subheader("Corpus coverage")
    page_size = st.selectbox("Sources per page", [10, 25, 50], index=1, key="coverage_size")
    if st.session_state.get("_coverage_size") != page_size:
        st.session_state["coverage_page"] = 1
    st.session_state["_coverage_size"] = page_size
    page = int(st.session_state.get("coverage_page", 1))
    audit = corpus_coverage(session, limit=page_size, offset=(page - 1) * page_size)
    totals = audit.totals
    columns = st.columns(4)
    columns[0].metric("Dated reports", f"{totals.dated_count} / {totals.article_count}")
    columns[1].metric("Outside stories", totals.unclustered_count)
    columns[2].metric("Missing source domain", totals.unknown_domain_article_count)
    columns[3].metric("Detected copies", totals.duplicate_count)
    st.caption(
        f"{totals.known_domain_count} known source domains · "
        f"{totals.undated_count} reports without publication dates · "
        f"{totals.clustered_count} reports assigned to stories. "
        "All counts include detected copies."
    )
    st.caption(audit.note)
    if not totals.article_count:
        st.info("No stored articles to audit. Ingest reports to inspect corpus coverage.")
        return
    pages = max(1, (audit.source_group_count + page_size - 1) // page_size)
    if page > pages:
        page = pages
        st.session_state["coverage_page"] = page
        audit = corpus_coverage(session, limit=page_size, offset=(page - 1) * page_size)
    selected = st.number_input(
        "Source page", min_value=1, max_value=pages, step=1, key="coverage_page"
    )
    if selected != page:
        audit = corpus_coverage(session, limit=page_size, offset=(selected - 1) * page_size)
    if not audit.sources:
        st.info("Source coverage changed while reading. Refresh to inspect the current page.")
        return
    frame = pd.DataFrame(
        [
            {
                "Source": row.source_domain or "(unknown domain)",
                "Reports": row.article_count,
                "Not flagged as copies": row.non_duplicate_count,
                "Detected copies": row.duplicate_count,
                "Missing publication date": row.undated_count,
                "Outside stories": row.unclustered_count,
            }
            for row in audit.sources
        ]
    )
    st.caption(
        f"Source groups {(selected - 1) * page_size + 1}–"
        f"{(selected - 1) * page_size + len(audit.sources)} of {audit.source_group_count}. "
        "Ordered by report count, then domain; unknown domains sort last on ties. "
        "Pages are live views and may move during ingestion."
    )
    st.bar_chart(
        frame.set_index("Source")[["Not flagged as copies", "Detected copies"]],
        horizontal=True,
        height=max(240, min(1000, len(frame) * 30)),
        sort=False,
        x_label="Source",
        y_label="Stored reports — sources on this page",
        color=["#67b7dc", "#e5ad62"],
    )
    st.dataframe(frame, hide_index=True, width="stretch")


def page_health() -> None:
    st.header("Health")
    settings = get_settings()
    llm = get_llm_settings()
    with session_scope() as session:
        embedder = get_embedder(settings)
        run = latest_run(session)
        cols = st.columns(4)
        cols[0].metric(
            "Articles", int(session.execute(select(func.count(Article.id))).scalar_one())
        )
        cols[1].metric(
            "Stories", int(session.execute(select(func.count(StoryCluster.id))).scalar_one())
        )
        cols[2].metric(
            "Near-duplicates",
            int(
                session.execute(
                    select(func.count(Article.id)).where(Article.is_near_duplicate.is_(True))
                ).scalar_one()
            ),
        )
        cols[3].metric("Version", __version__)

        render_corpus_coverage(session)

        st.subheader("Models and configuration")
        settings_frame = pd.DataFrame(
            [
                {"Setting": "Environment", "Value": settings.env},
                {"Setting": "Database", "Value": settings.database_url},
                {"Setting": "Embedding model", "Value": embedder.name},
                {"Setting": "Embedding backend", "Value": settings.embedding_backend},
                {"Setting": "Embedding dimension", "Value": embedder.dimension},
                {"Setting": "Device", "Value": detect_device()},
                {"Setting": "Cluster threshold", "Value": settings.cluster_threshold},
                {"Setting": "Cluster window (hours)", "Value": settings.cluster_window_hours},
                {"Setting": "Random seed", "Value": settings.random_seed},
                {"Setting": "Language model", "Value": llm.llm_provider},
            ]
        )
        st.dataframe(settings_frame, width="stretch", hide_index=True)

        st.subheader("Stored representations")
        reps_frame = pd.DataFrame(available_representations(session))
        if "method" in reps_frame.columns:
            reps_frame["method"] = reps_frame["method"].map(method_label)
        st.dataframe(
            reps_frame,
            width="stretch",
            hide_index=True,
            column_config=column_config(reps_frame),
        )

        st.subheader("Recent ingestion runs")
        runs = session.execute(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(10)
        ).scalars()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": r.id,
                        "source": r.source,
                        "status": r.status,
                        "started": fmt_time(r.started_at),
                        "fetched": r.fetched_count,
                        "inserted": r.inserted_count,
                        "duplicates": r.duplicate_count,
                        "failures": r.failure_count,
                    }
                    for r in runs
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        if run and run.errors:
            st.warning(f"Last run errors: {run.errors}")

        st.subheader("Recent evaluation runs")
        evals = session.execute(
            select(EvaluationRun).order_by(EvaluationRun.started_at.desc()).limit(5)
        ).scalars()
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "id": e.id,
                        "kind": e.kind,
                        "status": e.status,
                        "started": fmt_time(e.started_at),
                        "artifact_path": e.artifact_path,
                    }
                    for e in evals
                ]
            ),
            width="stretch",
            hide_index=True,
        )


def query_param(key: str) -> str:
    """Read one query parameter, tolerating Streamlit versions without them."""
    try:
        value = st.query_params.get(key)
    except Exception:  # pragma: no cover - depends on the Streamlit version
        return ""
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip()


def set_query_param(key: str, value: str) -> None:
    """Write a query parameter only when it changes, so the app cannot loop."""
    if query_param(key) == value:
        return
    with contextlib.suppress(Exception):  # depends on the Streamlit version
        st.query_params[key] = value


# Pages are declared once and Streamlit routes them, which is what retires the
# hand-rolled ``?page=`` handling this file used to carry: each page owns a real
# URL (``/stories``), the sidebar is generated, and "Open story" is a
# ``switch_page`` rather than a target parked in session state for the next run.
STORIES_PAGE = st.Page(page_top_stories, title="Stories", default=True)
STORY_PAGE = st.Page(page_story_detail, title="Story", url_path="story")
SEARCH_PAGE = st.Page(page_search, title="Search", url_path="search")
TOPICS_PAGE = st.Page(page_topics, title="Topics", url_path="topics")
EXPERIMENTS_PAGE = st.Page(page_experiments, title="Experiments", url_path="experiments")
HEALTH_PAGE = st.Page(page_health, title="Health", url_path="health")

ALL_PAGES = [STORIES_PAGE, STORY_PAGE, SEARCH_PAGE, TOPICS_PAGE, EXPERIMENTS_PAGE, HEALTH_PAGE]


def main() -> None:
    _init()
    st.markdown(CARD_CSS, unsafe_allow_html=True)
    # The generated sidebar nav always renders above everything else, which
    # puts the menu over the masthead and gives the diagnostic pages the same
    # weight as the news. So the nav is hidden and the sidebar is laid out by
    # hand: masthead first, then the two reading destinations - the Story
    # detail page is reached from a card, never from a menu - and the system
    # pages and the full disclaimer folded away until asked for.
    page = st.navigation(ALL_PAGES, position="hidden")
    with st.sidebar:
        st.title("NewsTrace")
        st.caption(SHORT_DISCLAIMER)
        st.page_link(STORIES_PAGE, label="Stories", icon=":material/newspaper:")
        st.page_link(SEARCH_PAGE, label="Search", icon=":material/search:")
        with st.expander("System"):
            st.page_link(TOPICS_PAGE, label="Topics", icon=":material/tag:")
            st.page_link(EXPERIMENTS_PAGE, label="Experiments", icon=":material/science:")
            st.page_link(HEALTH_PAGE, label="Health", icon=":material/monitor_heart:")
        with st.expander("What the counts mean"):
            st.caption(DISCLAIMER)
        st.caption(f"Version {__version__}")
    page.run()


main()
