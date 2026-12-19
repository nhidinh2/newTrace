"""Observed source breadth over a story's publication history."""

from __future__ import annotations

import csv
import io
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime

from newstrace.models import Article
from newstrace.stories import StoryArticles, publication_time_or_last
from newstrace.utils import ensure_utc

SOURCE_ARRIVAL_NOTE = (
    "First observed publication per domain in this story, excluding flagged near-duplicates. "
    "Domains are lowercased and space-trimmed; they do not establish independent ownership, "
    "original reporting, reliability or truth. Undated reports never establish an arrival time. "
    "The chart includes only observed dated reporting days, not ingestion times; missing "
    "coverage is not evidence of silence."
)


@dataclass
class SourceArrival:
    source_domain: str
    first_published_at: datetime | None
    last_published_at: datetime | None
    article_count: int
    undated_count: int
    first_article_id: int
    first_article_title: str
    first_article_url: str


@dataclass
class DailySourceArrival:
    day: date
    new_domain_count: int
    cumulative_domain_count: int


@dataclass
class StorySourceArrivals:
    sources: list[SourceArrival] = field(default_factory=list)
    days: list[DailySourceArrival] = field(default_factory=list)
    undated_only_domain_count: int = 0
    unknown_domain_report_count: int = 0
    excluded_duplicate_count: int = 0
    note: str = SOURCE_ARRIVAL_NOTE


def build_source_arrivals(bundle: StoryArticles) -> StorySourceArrivals:
    """Build a deterministic read-only view from current story membership.

    Ties use article IDs; undated-only sources sort last and link to their
    smallest-ID report without claiming that it was published first.
    """
    result = StorySourceArrivals()
    grouped: dict[str, list[Article]] = defaultdict(list)
    observed_days: set[date] = set()
    for article in bundle.articles:
        if article.is_near_duplicate:
            result.excluded_duplicate_count += 1
            continue
        domain = (article.source_domain or "").strip().lower()
        if not domain:
            result.unknown_domain_report_count += 1
            continue
        grouped[domain].append(article)
        published = ensure_utc(article.published_at)
        if published is not None:
            observed_days.add(published.astimezone(UTC).date())

    arrivals: dict[date, int] = defaultdict(int)
    for domain, articles in grouped.items():
        ordered = sorted(articles, key=lambda a: (publication_time_or_last(a), a.id))
        dated = [a for a in ordered if a.published_at is not None]
        first = dated[0] if dated else ordered[0]
        first_time = ensure_utc(first.published_at)
        last_time = ensure_utc(dated[-1].published_at) if dated else None
        if first_time is not None:
            first_time = first_time.astimezone(UTC)
        if first_time is None:
            result.undated_only_domain_count += 1
        else:
            arrivals[first_time.date()] += 1
        result.sources.append(
            SourceArrival(
                source_domain=domain,
                first_published_at=first_time,
                last_published_at=last_time.astimezone(UTC) if last_time is not None else None,
                article_count=len(articles),
                undated_count=len(articles) - len(dated),
                first_article_id=first.id,
                first_article_title=first.title,
                first_article_url=first.url,
            )
        )
    # A tuple avoids any sentinel timestamp colliding with a real timestamp.
    result.sources.sort(
        key=lambda s: (
            s.first_published_at is None,
            s.first_published_at or datetime.min,
            s.source_domain,
        )
    )
    cumulative = 0
    for day in sorted(observed_days):
        cumulative += arrivals[day]
        result.days.append(DailySourceArrival(day, arrivals[day], cumulative))
    return result


def source_arrivals_csv(arrivals: StorySourceArrivals) -> str:
    """Export exact UTC timestamps and neutralize formula-like text cells."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(SourceArrival.__dataclass_fields__))
    writer.writeheader()
    for source in arrivals.sources:
        row = asdict(source)
        for key, value in row.items():
            if isinstance(value, datetime):
                row[key] = value.isoformat()
            elif isinstance(value, str) and (
                value.lstrip().startswith(("=", "+", "-", "@"))
                or value.startswith(("\t", "\r", "\n"))
            ):
                row[key] = "'" + value
        writer.writerow(row)
    return output.getvalue()
