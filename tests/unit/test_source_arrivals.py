"""Source arrival accounting against explicit and independent counting oracles."""

import csv
import io
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta, timezone
from random import Random

import pytest

from newstrace.models import Article, StoryCluster
from newstrace.source_arrivals import build_source_arrivals, source_arrivals_csv
from newstrace.stories import StoryArticles
from newstrace.utils import ensure_utc


def article(i: int, domain: str, day: int | None, *, copy: bool = False) -> Article:
    return Article(
        id=i,
        title=f"Report {i}",
        url=f"https://reports.example/{i}",
        canonical_url=f"https://reports.example/{i}",
        source_domain=domain,
        published_at=datetime(2026, 8, day, tzinfo=UTC) if day else None,
        retrieved_at=datetime(2026, 12, 19, tzinfo=UTC),
        is_near_duplicate=copy,
        normalized_text_hash=str(i),
        normalized_title_hash=str(i),
    )


def bundle(articles: list[Article]) -> StoryArticles:
    return StoryArticles(story=StoryCluster(id=1), articles=articles)


def test_source_arrivals_link_earliest_dated_report_and_exclude_copies() -> None:
    articles = [
        article(1, " A.example ", None),
        article(2, "a.example", 18),
        article(3, "a.example", 18),
        article(4, "a.example", 20),
        article(5, "b.example", 19),
        article(6, "wire.example", 17, copy=True),
        article(7, "c.example", None),
        article(8, "c.example", None),
        article(9, " ", 16),
        article(10, "a.example", None, copy=True),
    ]
    result = build_source_arrivals(bundle(list(reversed(articles))))
    assert [s.source_domain for s in result.sources] == ["a.example", "b.example", "c.example"]
    first, _, undated = result.sources
    assert first.first_article_id == 2
    assert first.first_article_url == articles[1].url
    assert first.first_article_title == "Report 2"
    assert first.first_published_at == datetime(2026, 8, 18, tzinfo=UTC)
    assert first.last_published_at == datetime(2026, 8, 20, tzinfo=UTC)
    assert (first.article_count, first.undated_count) == (4, 1)
    assert undated.first_article_id == 7
    assert undated.first_published_at is undated.last_published_at is None
    assert (undated.article_count, undated.undated_count) == (2, 2)
    assert [(d.day.day, d.new_domain_count, d.cumulative_domain_count) for d in result.days] == [
        (18, 1, 1),
        (19, 1, 2),
        (20, 0, 2),
    ]
    assert result.undated_only_domain_count == 1
    assert result.unknown_domain_report_count == 1
    assert result.excluded_duplicate_count == 2
    assert articles[0].source_domain == " A.example "  # no relabelling or mutation


def test_source_arrivals_normalize_timezones_and_accept_naive_utc() -> None:
    articles = [
        article(1, "a.example", 18),
        article(2, "b.example", 19),
        article(3, "a.example", 20),
    ]
    articles[0].published_at = datetime(2026, 8, 19, 1, tzinfo=timezone(timedelta(hours=2)))
    articles[1].published_at = datetime(2026, 8, 18, 23)  # same UTC instant
    result = build_source_arrivals(bundle(articles))
    assert result.days[0].day == date(2026, 8, 18)
    assert result.days[0].new_domain_count == 2
    assert [s.source_domain for s in result.sources] == ["a.example", "b.example"]
    assert all(s.first_published_at.tzinfo is UTC for s in result.sources)
    assert articles[0].published_at.utcoffset() == timedelta(hours=2)


@pytest.mark.parametrize("mode", ["empty", "copies", "unknown", "undated"])
def test_no_dated_known_sources_never_invents_arrivals(mode: str) -> None:
    articles = {
        "empty": [],
        "copies": [article(1, "a.example", 18, copy=True)],
        "unknown": [article(1, "", 18)],
        "undated": [article(1, "a.example", None)],
    }[mode]
    result = build_source_arrivals(bundle(articles))
    assert result.days == []
    assert result.undated_only_domain_count == (mode == "undated")
    assert result.unknown_domain_report_count == (mode == "unknown")
    assert result.excluded_duplicate_count == (mode == "copies")
    assert len(result.sources) == (mode == "undated")


def test_actual_max_timestamp_is_dated_and_sorts_before_undated_sources() -> None:
    dated = article(1, "z.example", 18)
    dated.published_at = datetime.max.replace(tzinfo=UTC)
    result = build_source_arrivals(bundle([article(2, "a.example", None), dated]))
    assert [s.source_domain for s in result.sources] == ["z.example", "a.example"]
    assert result.days[0].day == date.max


@pytest.mark.parametrize("seed", range(8))
def test_seeded_populations_match_set_counting_oracle_and_are_order_invariant(seed: int) -> None:
    rng = Random(seed)
    articles = [
        article(
            i,
            rng.choice(["a.example", "B.EXAMPLE ", "c.example", ""]),
            rng.choice([None, 18, 19, 20]),
            copy=rng.random() < 0.25,
        )
        for i in range(1, 101)
    ]
    eligible = [a for a in articles if not a.is_near_duplicate and a.source_domain.strip()]
    result = build_source_arrivals(bundle(articles))
    domains = {a.source_domain.strip().lower() for a in eligible}
    assert {s.source_domain for s in result.sources} == domains
    for point in result.days:
        expected = {
            a.source_domain.strip().lower()
            for a in eligible
            if a.published_at and ensure_utc(a.published_at).date() <= point.day
        }
        assert point.cumulative_domain_count == len(expected)
    assert sum(
        s.article_count for s in result.sources
    ) + result.unknown_domain_report_count + result.excluded_duplicate_count == len(articles)
    before = asdict(result)
    rng.shuffle(articles)
    assert asdict(build_source_arrivals(bundle(articles))) == before


def test_rebuild_reflects_changed_dates_domains_and_copy_flags() -> None:
    report = article(1, "a.example", None)
    reports = bundle([report])
    assert build_source_arrivals(reports).undated_only_domain_count == 1
    report.published_at = datetime(2026, 8, 18, tzinfo=UTC)
    report.source_domain = "b.example"
    updated = build_source_arrivals(reports)
    assert updated.sources[0].source_domain == "b.example"
    assert updated.days[0].cumulative_domain_count == 1
    report.is_near_duplicate = True
    assert build_source_arrivals(reports).sources == []


@pytest.mark.parametrize(
    "title", ["=1+1", "+1+1", "-1+1", "@SUM(1)", "  =1+1", "\tword", "\rword", "\nword"]
)
def test_csv_preserves_exact_times_and_neutralizes_spreadsheet_formulas(title: str) -> None:
    report = article(1, "a.example", 18)
    report.title = title
    report.published_at = datetime(2026, 8, 18, 6, 1, 2, 123456, tzinfo=UTC)
    arrivals = build_source_arrivals(bundle([report, article(2, "undated.example", None)]))
    rows = list(csv.DictReader(io.StringIO(source_arrivals_csv(arrivals))))
    assert rows[0]["first_article_title"] == "'" + title
    assert rows[0]["first_published_at"] == "2026-08-18T06:01:02.123456+00:00"
    assert rows[1]["first_published_at"] == ""
    assert arrivals.sources[0].first_article_title == title


def test_csv_handles_quoted_multiline_titles_and_empty_sources() -> None:
    report = article(1, "a.example", 18)
    report.title = 'A report, "quoted"\nwith a second line'
    rows = list(
        csv.DictReader(io.StringIO(source_arrivals_csv(build_source_arrivals(bundle([report])))))
    )
    assert rows[0]["first_article_title"] == report.title
    assert (
        list(csv.DictReader(io.StringIO(source_arrivals_csv(build_source_arrivals(bundle([]))))))
        == []
    )
