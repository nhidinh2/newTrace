"""Feed outcomes retain usable reports and distinguish failure from emptiness."""

import json
from unittest.mock import Mock

import httpx
import pytest

from newstrace.ingestion.feed_audit import FeedOutcome, RssFeedAudit, saved_rss_feed_audit
from newstrace.ingestion.rss import RssAdapter

EMPTY = '<rss version="2.0"><channel><title>Empty</title></channel></rss>'
GOOD = (
    '<rss version="2.0"><channel><title>Feed</title><item><title>Usable headline</title>'
    "<link>https://ok.example/report</link></item></channel></rss>"
)
WARNING = GOOD.removesuffix("</channel></rss>")


@pytest.mark.parametrize(
    ("text", "status", "count", "skipped"),
    [
        (EMPTY, "empty", 0, 0),
        ('<feed xmlns="http://www.w3.org/2005/Atom"><title>Empty</title></feed>', "empty", 0, 0),
        (GOOD, "parsed", 1, 0),
        (WARNING, "parse_warning", 1, 0),
        ("", "parse_failed", 0, 0),
        ("not xml", "parse_failed", 0, 0),
        ("<html><body>Access denied</body></html>", "parse_failed", 0, 0),
        ('<rss version="2.0"><channel>', "parse_failed", 0, 0),
        (
            '<rss version="2.0"><channel><item><title>No link</title></item></channel></rss>',
            "parse_warning",
            0,
            1,
        ),
    ],
)
def test_classify_feed(text, status, count, skipped):
    adapter = RssAdapter(Mock(get_text=Mock(return_value=text)))
    articles = list(adapter.fetch(feeds=["https://feed.example/rss"], topic="news"))
    assert len(articles) == count
    assert len(adapter.outcomes) == 1
    assert adapter.outcomes[0].status == status
    assert adapter.outcomes[0].article_count == count
    assert adapter.outcomes[0].skipped_entry_count == skipped
    assert adapter.outcomes[0].topic == "news"


def test_fetch_errors_do_not_leak_urls_or_exception_text(caplog):
    secret_url = "https://user:secret@feed.example/private/token?api_key=sensitive"
    response = httpx.Response(403, request=httpx.Request("GET", secret_url))
    error = httpx.HTTPStatusError(
        f"private exception {secret_url}", request=response.request, response=response
    )
    adapter = RssAdapter(Mock(get_text=Mock(side_effect=[error, EMPTY])))
    assert list(adapter.fetch(feeds=[secret_url, "https://good.example/rss"], topic="news")) == []
    assert [row.status for row in adapter.outcomes] == ["fetch_failed", "empty"]
    assert adapter.outcomes[0].http_status == 403
    assert adapter.outcomes[0].issue == "http_error"
    audit = RssFeedAudit(
        configured_feed_count=2, collection_complete=True, outcomes=adapter.outcomes
    )
    output = audit.model_dump_json() + json.dumps(audit.messages()) + caplog.text
    for private in ("secret", "sensitive", "feed.example", "/private/token", "private exception"):
        assert private not in output


def test_parse_exception_continues_to_next_feed(monkeypatch):
    from newstrace.ingestion import rss

    parse = rss.feedparser.parse

    def failing(text):
        if text == "raise":
            raise ValueError("private parser details")
        return parse(text)

    monkeypatch.setattr(rss.feedparser, "parse", failing)
    fetcher = Mock(get_text=Mock(side_effect=["raise", GOOD]))
    adapter = RssAdapter(fetcher)
    assert len(list(adapter.fetch(feeds=["bad", "good"]))) == 1
    assert [row.status for row in adapter.outcomes] == ["parse_failed", "parsed"]
    assert adapter.outcomes[0].issue == "parse_error"


def test_outcomes_accumulate_across_topics_and_number_each_feed():
    adapter = RssAdapter(Mock(get_text=Mock(return_value=EMPTY)))
    adapter.fetch(feeds=["same", "same"], topic="first")
    adapter.fetch(feeds=["same"], topic="second")
    assert [(row.topic, row.feed_number) for row in adapter.outcomes] == [
        ("first", 1),
        ("first", 2),
        ("second", 1),
    ]


@pytest.mark.parametrize(
    ("statuses", "complete", "configured", "expected"),
    [
        ([], True, 0, "not_configured"),
        ([], False, 0, "incomplete"),
        (["empty"], True, 2, "incomplete"),
        (["empty"], True, 1, "complete"),
        (["parsed", "empty"], True, 2, "complete"),
        (["parse_warning"], True, 1, "partial"),
        (["fetch_failed", "empty"], True, 2, "partial"),
        (["parse_failed", "fetch_failed"], True, 2, "failed"),
    ],
)
def test_coverage_status_and_roundtrip(statuses, complete, configured, expected):
    audit = RssFeedAudit(
        configured_feed_count=configured,
        collection_complete=complete,
        outcomes=[
            FeedOutcome(feed_number=i + 1, status=status) for i, status in enumerate(statuses)
        ],
    )
    assert audit.coverage_status == expected
    assert (
        audit.attempted_feed_count
        == audit.successful_feed_count + audit.warning_feed_count + audit.failed_feed_count
    )
    saved = saved_rss_feed_audit({"rss_feed_audit": json.loads(audit.model_dump_json())})
    assert saved == audit
    assert saved.model_dump() == audit.model_dump()


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"rss_feed_audit": None},
        {"rss_feed_audit": {"schema_version": 99}},
        {"rss_feed_audit": []},
    ],
)
def test_unavailable_audit_is_not_measured_zero(config):
    assert saved_rss_feed_audit(config) is None
