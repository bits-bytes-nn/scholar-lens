"""Token-bucket pacing and Retry-After penalties (no real waiting)."""

from __future__ import annotations

from typing import Any

import pytest

from scholar_lens.adapters.http.rate_limit import RateLimiter


class _FakeClock:
    """Deterministic monotonic clock + sleep that advances it (no real waiting)."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.now += seconds


def _limiter_with_clock(clock: _FakeClock, **kwargs: Any) -> RateLimiter:
    return RateLimiter(
        **kwargs,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        async_sleep=clock.async_sleep,
    )


def test_rate_limiter_rejects_nonpositive_args() -> None:
    with pytest.raises(ValueError):
        RateLimiter(rate=0, per=1.0)
    with pytest.raises(ValueError):
        RateLimiter(rate=1.0, per=0)


def test_rate_limiter_allows_burst_then_paces() -> None:
    clock = _FakeClock()
    # 1 token per 2s, capacity 1 → first acquire is free, second must wait ~2s.
    limiter = _limiter_with_clock(clock, rate=1.0, per=2.0, name="t")

    start = clock.now
    limiter.acquire()  # immediate (full bucket)
    assert clock.now == start
    limiter.acquire()  # must pace
    assert clock.now - start == pytest.approx(2.0, abs=1e-6)


def test_rate_limiter_penalize_blocks_until_retry_after() -> None:
    clock = _FakeClock()
    limiter = _limiter_with_clock(clock, rate=10.0, per=1.0, name="t")

    start = clock.now
    limiter.penalize(5.0)
    limiter.acquire()  # blocked by the penalty even though tokens were plentiful
    assert clock.now - start >= 5.0


def test_rate_limiter_penalize_ignores_nonpositive() -> None:
    limiter = RateLimiter(rate=1.0, per=1.0)
    limiter.penalize(0)
    limiter.penalize(-3)
    assert limiter._blocked_until == 0.0


def test_rate_limiter_no_unbounded_burst_after_penalty() -> None:
    # Regression: a long penalty must never be credited as accrued tokens beyond
    # the bucket capacity when it clears. Drive the refill clock across a 30s
    # penalty and assert tokens are capped at capacity (== rate), not 30*rate.
    clock = _FakeClock()
    limiter = _limiter_with_clock(clock, rate=5.0, per=1.0, name="t")

    limiter.penalize(30.0)
    # Simulate the acquire() poll loop ticking through the penalty window.
    for _ in range(35):
        with limiter._lock:
            limiter._time_until_available(clock.monotonic())
        clock.sleep(1.0)
    # Penalty long cleared; tokens must not exceed capacity.
    assert limiter._tokens <= limiter._capacity
    assert limiter._capacity == 5.0


@pytest.mark.parametrize(
    ("header", "expected"),
    [("3600", 60.0), ("12", 12.0), ("inf", 0.0), ("nan", 0.0), ("soon", 0.0)],
)
def test_arxiv_retry_after_is_capped(header: str, expected: float) -> None:
    from types import SimpleNamespace

    from scholar_lens.adapters.http.rate_limit import (
        MAX_RETRY_AFTER_SECONDS,
        arxiv_retry_after_seconds,
    )

    assert MAX_RETRY_AFTER_SECONDS == 60.0
    error = Exception("429")
    error.response = SimpleNamespace(headers={"Retry-After": header})  # type: ignore[attr-defined]
    assert arxiv_retry_after_seconds(error) == expected


async def test_arxiv_html_fetch_is_paced_and_penalty_capped() -> None:
    import httpx

    from scholar_lens.adapters.documents.parser import ContentParseError, HTMLParser

    clock = _FakeClock()
    limiter = _limiter_with_clock(clock, rate=1.0, per=3.0, name="arxiv")
    statuses = iter([200, 429, 429, 429])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), headers={"Retry-After": "86400"})

    html = HTMLParser(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        rate_limiter=limiter,
    )
    start = clock.now
    await html._fetch_html_from_url("https://arxiv.org/html/1")
    with pytest.raises(ContentParseError):
        await html._fetch_html_from_url("https://arxiv.org/html/2")
    # The second request waited its turn, then each of its two retries waited
    # out a day-long Retry-After held to the cap, not a day.
    assert clock.now - start == pytest.approx(3.0 + 2 * 60.0)
    assert limiter._blocked_until - clock.now == pytest.approx(60.0)


def test_arxiv_pdf_download_is_paced_and_penalty_capped(tmp_path: Any) -> None:
    from unittest.mock import MagicMock

    import requests
    import responses

    from scholar_lens.adapters.http.rate_limit import ARXIV_RETRIES
    from scholar_lens.adapters.scholarly.arxiv import ArxivHandler

    clock = _FakeClock()
    limiter = _limiter_with_clock(clock, rate=1.0, per=3.0, name="arxiv")
    handler = ArxivHandler(client=MagicMock(), rate_limiter=limiter)
    with responses.RequestsMock() as mock:
        for name in ("1", "2"):
            for _ in range(ARXIV_RETRIES + 1):  # each try answers 429
                mock.add(
                    responses.GET,
                    f"https://arxiv.org/pdf/{name}",
                    status=429,
                    headers={"Retry-After": "86400"},
                )
        start = clock.now
        for name in ("1", "2"):
            with pytest.raises(requests.HTTPError):
                handler._download(
                    f"https://arxiv.org/pdf/{name}", tmp_path / f"{name}.pdf"
                )
    # Every request after the first waited out one capped penalty (60 s,
    # not the day the server asked for), and the last set a new one.
    requests_made = 2 * (ARXIV_RETRIES + 1)
    assert clock.now - start == pytest.approx(60.0 * (requests_made - 1))
    assert limiter._blocked_until - clock.now == pytest.approx(60.0)


def test_a_429_in_the_message_alone_is_not_a_rate_limit() -> None:
    from types import SimpleNamespace

    from scholar_lens.adapters.http.rate_limit import arxiv_retry_after_seconds

    not_found = Exception("404 for https://arxiv.org/abs/2405.04291")
    not_found.response = SimpleNamespace(headers={}, status_code=404)  # type: ignore[attr-defined]
    assert arxiv_retry_after_seconds(not_found) == 0.0
    limited = Exception("rate limited")
    limited.response = SimpleNamespace(headers={}, status_code=429)  # type: ignore[attr-defined]
    assert arxiv_retry_after_seconds(limited) == 30.0


async def test_acquire_async_waits_on_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    clock = _FakeClock()
    # No async_sleep given: the event loop's sleep.
    limiter = RateLimiter(rate=1.0, per=2.0, name="t", monotonic=clock.monotonic)
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await limiter.acquire_async()
    await limiter.acquire_async()
    assert waits == [pytest.approx(2.0)]


def test_an_asset_429_holds_the_api_limiter_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scholar_lens.adapters.http.rate_limit as rl

    clock = _FakeClock()
    api = _limiter_with_clock(clock, rate=1.0, per=3.0, name="api")
    assets = _limiter_with_clock(clock, rate=4.0, per=1.0, name="assets")
    monkeypatch.setattr(rl, "ARXIV_RATE_LIMITER", api)
    monkeypatch.setattr(rl, "ARXIV_ASSET_LIMITER", assets)
    rl.arxiv_asset_penalty(30.0)
    start = clock.now
    api.acquire()
    assert clock.now - start >= 30.0
    start = clock.now
    clock.now = start - 30.0  # rewind: the asset limiter waits the same 30 s
    assets.acquire()
    assert clock.now >= start


async def test_the_last_html_5xx_holds_later_arxiv_requests() -> None:
    import httpx

    from scholar_lens.adapters.documents.parser import ContentParseError, HTMLParser

    holds: list[float] = []

    class Limiter:
        async def acquire_async(self) -> None: ...

        def penalize(self, seconds: float) -> None:
            holds.append(seconds)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, request=request)

    parser = HTMLParser.__new__(HTMLParser)
    parser._async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    parser._limiter = Limiter()  # type: ignore[assignment]
    with pytest.raises(ContentParseError):
        await parser._fetch_html_from_url("https://arxiv.org/html/1")
    assert holds[-1] > 0 and len(holds) == 3


def test_githubs_retry_after_wait_is_capped() -> None:
    from types import SimpleNamespace

    from scholar_lens.adapters.github.publisher import (
        _GITHUB_MAX_RATE_LIMIT_WAIT_SECONDS,
        _CappedGithubRetry,
    )

    retry = _CappedGithubRetry(total=3, max_rate_limit_wait=120)
    response = SimpleNamespace(headers={"Retry-After": "3600"})
    assert retry.get_retry_after(response) == _GITHUB_MAX_RATE_LIMIT_WAIT_SECONDS  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "seconds"),
    [
        ("7", 7.0),
        ("0.5", 0.5),
        ("-3", 0.0),
        ("Sun, 20 Dec 2026 00:00:30 GMT", 30.0),
        ("Sat, 19 Dec 2026 23:00:00 GMT", 0.0),
        ("soon", None),
        ("", None),
        (None, None),
        ("inf", None),
    ],
)
def test_retry_after_reads_seconds_and_http_dates(
    raw: str | None, seconds: float | None
) -> None:
    from datetime import UTC, datetime

    from scholar_lens.adapters.http.rate_limit import parse_retry_after

    now = datetime(2026, 12, 20, tzinfo=UTC).timestamp()
    assert parse_retry_after(raw, now=now) == seconds


def test_a_hint_of_any_host_is_read_without_the_arxiv_default() -> None:
    import httpx

    from scholar_lens.adapters.http.rate_limit import retry_after_seconds

    def error(status: int, headers: dict[str, str]) -> httpx.HTTPStatusError:
        request = httpx.Request("GET", "https://docs.x.dev/a")
        response = httpx.Response(status, headers=headers, request=request)
        return httpx.HTTPStatusError("x", request=request, response=response)

    assert retry_after_seconds(error(429, {})) is None  # no arXiv 30 s default
    assert retry_after_seconds(error(503, {"Retry-After": "7"})) == 7.0
    assert retry_after_seconds(error(503, {"Retry-After": "soon"})) == 0.0
    assert retry_after_seconds(error(429, {"Retry-After": "9999"})) == 60.0
