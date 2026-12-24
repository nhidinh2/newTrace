"""Server-requested retry delays, tested without network or real waiting."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import ValidationError

from newstrace.config import Settings, SourcePolicy, get_settings
from newstrace.ingestion.http import HttpFetcher, RateLimiter, ResponseCache, retry_after_seconds

URL = "https://publisher.example/feed"
NOW = datetime(2026, 12, 24, 15, 0, tzinfo=UTC)


class Clock:
    def __init__(self) -> None:
        self.elapsed = 0.0
        self.sleeps: list[float] = []
        self.wall_offset = timedelta()

    def monotonic(self) -> float:
        return 100 + self.elapsed

    def now(self) -> datetime:
        return NOW + timedelta(seconds=self.elapsed) + self.wall_offset

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.sleeps.append(seconds)
        self.elapsed += seconds


def fetcher_for(
    tmp_path: Path, clock: Clock, *, use_cache: bool = True, **settings: object
) -> HttpFetcher:
    return HttpFetcher(
        get_settings().model_copy(update=settings),
        cache=ResponseCache(tmp_path),
        sleep=clock.sleep,
        clock=clock.monotonic,
        now=clock.now,
        use_cache=use_cache,
        policy=SourcePolicy(rate_limits={"default_min_interval_seconds": 0}),
    )


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        (" \t17\t ", 17),
        ("00017", 17),
        ("0", 0),
        ("Thu, 24 Dec 2026 15:00:17 GMT", 17),
        ("Thursday, 24-Dec-26 15:00:17 GMT", 17),
        ("Thu Dec 24 15:00:17 2026", 17),
        ("Thu, 24 Dec 2026 14:00:00 GMT", 0),
        ("Thu, 24 Dec 2026 15:00:00 GMT", 0),
        ("not a date", None),
        ("Thu, 99 Dec 2026 15:00:17 GMT", None),
        ("Thu, 24 Dec 999999 15:00:17 GMT", None),
        ("-1", None),
        ("+17", None),
        ("1.5", None),
        ("NaN", None),
        ("inf", None),
        ("1e2", None),
        ("\u0661\u0667", None),
        ("17, 19", None),
        ("9" * 5000, float("inf")),
    ],
)
def test_header_forms(header: str | None, expected: float | None) -> None:
    assert retry_after_seconds(header, now=NOW) == expected


@respx.mock
@pytest.mark.parametrize("status", [408, 425, 429, 500, 502, 503, 504])
@pytest.mark.parametrize("header", ["17", "Thu, 24 Dec 2026 15:00:17 GMT"])
def test_server_delay_is_a_lower_bound(tmp_path: Path, status: int, header: str) -> None:
    clock = Clock()
    observed: list[float] = []

    def serve(request: httpx.Request) -> httpx.Response:
        observed.append(clock.elapsed)
        if len(observed) == 1:
            return httpx.Response(status, headers={"Retry-After": header})
        return httpx.Response(200, text="fresh")

    route = respx.get(URL).mock(side_effect=serve)
    with fetcher_for(tmp_path, clock) as fetcher:
        assert fetcher.get_text(URL) == "fresh"
    assert route.call_count == 2
    assert observed == [0, 17]
    assert clock.sleeps == [17]


@respx.mock
@pytest.mark.parametrize("header", [None, "garbage", "-5", "1.5", "0", "yesterday"])
def test_missing_or_invalid_header_keeps_local_backoff(tmp_path: Path, header: str | None) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(503, headers={"Retry-After": header} if header is not None else {}),
            httpx.Response(200, text="ok"),
        ]
    )
    with fetcher_for(tmp_path, clock, http_backoff_base_seconds=4) as fetcher:
        assert fetcher.get_text(URL) == "ok"
    assert route.call_count == 2
    assert len(clock.sleeps) == 1
    assert 4 <= clock.sleeps[0] <= 6


@respx.mock
@pytest.mark.parametrize("spacing,backoff,server", [(30, 4, 17), (10, 20, 5), (10, 1, 17)])
def test_wait_combines_lower_bounds_without_adding_them(
    tmp_path: Path, spacing: float, backoff: float, server: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = Clock()
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": str(int(server))}),
            httpx.Response(200, text="ok"),
        ]
    )
    with fetcher_for(tmp_path, clock, http_backoff_base_seconds=backoff) as fetcher:
        monkeypatch.setattr(fetcher, "_backoff", lambda attempt: backoff)
        fetcher.limiter = RateLimiter(spacing, clock=clock.monotonic)
        assert fetcher.get_text(URL) == "ok"
    assert clock.sleeps == [max(spacing, backoff, server)]


@respx.mock
def test_repeated_headers_restart_delay_from_each_response(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "17"}),
            httpx.Response(503, headers={"Retry-After": "23"}),
            httpx.Response(200, text="ok"),
        ]
    )
    with fetcher_for(tmp_path, clock) as fetcher:
        assert fetcher.get_text(URL) == "ok"
    assert route.call_count == 3
    assert clock.sleeps == [17, 23]


@respx.mock
@pytest.mark.parametrize("header", ["61", "9" * 5000, "Thu, 24 Dec 2026 16:00:00 GMT"])
def test_overlong_delays_fail_without_early_retry(tmp_path: Path, header: str) -> None:
    clock = Clock()
    route = respx.get(URL).mock(return_value=httpx.Response(429, headers={"Retry-After": header}))
    with fetcher_for(tmp_path, clock) as fetcher:
        with pytest.raises(
            httpx.HTTPStatusError, match="http_retry_after_max_wait_seconds=60"
        ) as exc:
            fetcher.get_text(URL)
        assert exc.value.response.status_code == 429
        assert str(exc.value.request.url) == URL
        # Reusing the fetcher cannot bypass an outstanding rejected delay.
        with pytest.raises(httpx.HTTPStatusError, match="no request sent"):
            fetcher.get_text("https://publisher.example/another", refresh=True)
    assert route.call_count == 1
    assert clock.sleeps == []
    assert list(tmp_path.glob("*.json")) == []


@respx.mock
def test_rejected_delay_can_be_waited_after_time_passes(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(503, headers={"Retry-After": "120"}),
            httpx.Response(200, text="ok"),
        ]
    )
    with fetcher_for(tmp_path, clock) as fetcher:
        with pytest.raises(httpx.HTTPStatusError, match="exceeds"):
            fetcher.get_text(URL)
        clock.elapsed = 60
        assert fetcher.get_text(URL) == "ok"
    assert route.call_count == 2
    assert clock.sleeps == [60]


@respx.mock
def test_custom_ceiling_and_zero_wait_policy(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(503, headers={"Retry-After": "61"}), httpx.Response(200)]
    )
    with fetcher_for(tmp_path, clock, http_retry_after_max_wait_seconds=61) as fetcher:
        fetcher.get_text(URL)
    assert route.call_count == 2
    assert clock.sleeps == [61]
    clock = Clock()
    route.mock(return_value=httpx.Response(503, headers={"Retry-After": "1"}))
    with (
        fetcher_for(
            tmp_path, clock, http_retry_after_max_wait_seconds=0, use_cache=False
        ) as fetcher,
        pytest.raises(httpx.HTTPStatusError, match="exceeds"),
    ):
        fetcher.get_text(URL, refresh=True)
    assert clock.sleeps == []


@respx.mock
def test_final_attempt_retains_host_cooldown_but_does_not_sleep(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(return_value=httpx.Response(429, headers={"Retry-After": "17"}))
    other_path = respx.get("https://publisher.example/other").mock(return_value=httpx.Response(200))
    other_host = respx.get("https://other.example/feed").mock(return_value=httpx.Response(200))
    with fetcher_for(tmp_path, clock, http_max_retries=1) as fetcher:
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.get_text(URL)
        assert clock.sleeps == []
        fetcher.get_text("https://other.example/feed")
        assert clock.sleeps == []
        # A wall-clock jump does not erase a delta-seconds cooldown.
        clock.wall_offset = timedelta(days=1)
        fetcher.get_text("https://publisher.example/other")
    assert route.call_count == other_path.call_count == other_host.call_count == 1
    assert clock.sleeps == [17]


@respx.mock
def test_expired_cooldown_does_not_add_a_sleep(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "17"}), httpx.Response(200)]
    )
    with fetcher_for(tmp_path, clock, http_max_retries=1) as fetcher:
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.get_text(URL)
        clock.elapsed = 18
        fetcher.get_text(URL)
    assert route.call_count == 2
    assert clock.sleeps == []


@respx.mock
def test_cached_body_survives_failed_refresh_without_waiting(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(200, text="cached success"),
            httpx.Response(503, headers={"Retry-After": "17"}, text="do not cache"),
            httpx.Response(200, text="fresh success"),
        ]
    )
    with fetcher_for(tmp_path, clock, http_max_retries=1) as fetcher:
        assert fetcher.get_text(URL) == "cached success"
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.get_text(URL, refresh=True)
        assert fetcher.get_text(URL) == "cached success"
        assert clock.sleeps == []
        assert fetcher.get_text(URL, refresh=True) == "fresh success"
        assert fetcher.get_text(URL) == "fresh success"
    assert route.call_count == 3
    assert clock.sleeps == [17]


@respx.mock
def test_redirected_throttling_covers_original_and_final_hosts(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        return_value=httpx.Response(302, headers={"Location": "https://cdn.example/feed"})
    )
    final = respx.get("https://cdn.example/feed").mock(
        side_effect=[httpx.Response(429, headers={"Retry-After": "17"}), httpx.Response(200)]
    )
    with fetcher_for(tmp_path, clock, http_max_retries=1) as fetcher:
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.get_text(URL)
        fetcher.get_text("https://cdn.example/feed")
    assert route.call_count == 1
    assert final.call_count == 2
    assert clock.sleeps == [17]


@respx.mock
def test_nonretryable_status_is_not_retried_or_deferred(tmp_path: Path) -> None:
    clock = Clock()
    route = respx.get(URL).mock(
        side_effect=[httpx.Response(404, headers={"Retry-After": "17"}), httpx.Response(200)]
    )
    with fetcher_for(tmp_path, clock) as fetcher:
        with pytest.raises(httpx.HTTPStatusError):
            fetcher.get_text(URL)
        fetcher.get_text(URL)
    assert route.call_count == 2
    assert clock.sleeps == []


@pytest.mark.parametrize("ceiling", [-1, float("inf"), float("nan")])
def test_invalid_wait_ceiling_is_rejected(ceiling: float) -> None:
    with pytest.raises(ValidationError, match="http_retry_after_max_wait_seconds"):
        Settings(http_retry_after_max_wait_seconds=ceiling)


@pytest.mark.parametrize("attempts", [0, -1])
def test_invalid_attempt_count_is_rejected(attempts: int) -> None:
    with pytest.raises(ValidationError, match="http_max_retries"):
        Settings(http_max_retries=attempts)


@respx.mock
@pytest.mark.parametrize("adapter_name", ["rss", "gdelt"])
def test_adapters_parse_successful_response_after_throttling(
    tmp_path: Path, adapter_name: str
) -> None:
    from newstrace.ingestion.gdelt import GDELT_DOC_ENDPOINT, GdeltAdapter
    from newstrace.ingestion.rss import RssAdapter

    fixtures = Path(__file__).parents[1] / "fixtures"
    clock = Clock()
    url = URL if adapter_name == "rss" else GDELT_DOC_ENDPOINT
    body = (
        fixtures / ("rss_sample.xml" if adapter_name == "rss" else "gdelt_sample.json")
    ).read_text()
    route = respx.get(url).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "17"}),
            httpx.Response(200, text=body),
        ]
    )
    with fetcher_for(tmp_path, clock) as fetcher:
        if adapter_name == "rss":
            articles = list(RssAdapter(fetcher).fetch(feeds=[url], topic="ai_models"))
        else:
            articles = list(GdeltAdapter(fetcher).fetch(query="AI", topic="ai_models"))
    assert articles
    assert all(a.source_adapter == adapter_name and a.topic == "ai_models" for a in articles)
    assert route.call_count == 2
    assert clock.sleeps == [17]


@respx.mock
def test_rss_continues_other_hosts_without_hammering_blocked_publisher(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from newstrace.ingestion.rss import RssAdapter

    clock = Clock()
    blocked = respx.get(URL).mock(return_value=httpx.Response(503, headers={"Retry-After": "120"}))
    blocked_next = respx.get("https://publisher.example/other").mock(
        return_value=httpx.Response(200)
    )
    body = (Path(__file__).parents[1] / "fixtures" / "rss_sample.xml").read_text()
    healthy = respx.get("https://healthy.example/feed").mock(
        return_value=httpx.Response(200, text=body)
    )
    with fetcher_for(tmp_path, clock) as fetcher:
        articles = list(
            RssAdapter(fetcher).fetch(
                feeds=[URL, "https://publisher.example/other", "https://healthy.example/feed"]
            )
        )
    assert articles
    assert blocked.call_count == healthy.call_count == 1
    assert blocked_next.call_count == 0
    assert clock.sleeps == []
    assert "http_retry_after_max_wait_seconds=60" in caplog.text


def test_wait_ceiling_is_environment_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEWSTRACE_HTTP_RETRY_AFTER_MAX_WAIT_SECONDS", "23")
    assert Settings().http_retry_after_max_wait_seconds == 23
