"""URL keys and joins: one key for the crawl, the search dedupe and the
post's link check, and no malformed URL ends a run."""

from __future__ import annotations

import pytest

from scholar_lens.domain.markdown.links import link_key
from scholar_lens.domain.research import page_key
from scholar_lens.domain.urls import canonical_query, join_url, normalize_url, url_host


class TestNormalizeUrl:
    def test_lowercases_scheme_and_host_only(self) -> None:
        assert normalize_url("HTTPS://Ex.com/Path/") == "https://ex.com/Path"

    def test_paths_differing_in_case_are_distinct_pages(self) -> None:
        assert normalize_url("https://x.com/guide/Sub") != normalize_url(
            "https://x.com/guide/sub"
        )

    def test_keeps_the_query_and_drops_the_fragment(self) -> None:
        assert normalize_url("https://x.com/a/?b=1#c") == "https://x.com/a?b=1"

    def test_query_order_and_tracking_parameters_do_not_matter(self) -> None:
        assert (
            normalize_url("https://x.com/a?utm_source=t&b=2&a=1&fbclid=z")
            == normalize_url("https://x.com/a?a=1&b=2")
            == "https://x.com/a?a=1&b=2"
        )
        assert normalize_url("https://x.com/a?utm_medium=x") == "https://x.com/a"

    def test_a_malformed_url_is_its_own_key(self) -> None:
        url = "http://[your-host]:8000/v1"
        assert normalize_url(url) == url


def test_canonical_query_keeps_each_part_as_written() -> None:
    assert canonical_query("q=a%20b&&UTM_Campaign=x&flag") == "flag&q=a%20b"


class TestPageKey:
    def test_pages_selected_by_their_query_are_distinct(self) -> None:
        # Regression: the query was dropped, so the second forum page was
        # skipped as already read.
        a = "https://openreview.net/forum?id=A"
        b = "https://openreview.net/forum?id=B"
        assert page_key(a) != page_key(b)
        assert page_key(a) == page_key("https://openreview.net/forum/?id=A#x")

    def test_link_key_is_the_page_key_without_scheme_and_www(self) -> None:
        a = "https://www.openreview.net/forum?utm_source=x&id=A"
        assert link_key(a) == "openreview.net/forum?id=A"
        assert link_key(a) == link_key("http://openreview.net/forum?id=A")
        assert link_key(a) != link_key("https://openreview.net/forum?id=B")

    def test_link_key_of_a_malformed_url_is_none(self) -> None:
        assert link_key("http://[your-host]:8000/v1") is None


class TestJoinUrl:
    def test_resolves_a_relative_reference(self) -> None:
        assert join_url("https://x.com/docs/a", "b#c") == "https://x.com/docs/b#c"

    @pytest.mark.parametrize(
        ("base", "reference"),
        [
            ("https://x.com/", "http://[your-host]:8000/v1"),
            ("https://x.com/", "http://[::1/"),
            ("http://[your-host]/", "a.html"),
        ],
    )
    def test_a_reference_urllib_cannot_parse_is_none(
        self, base: str, reference: str
    ) -> None:
        assert join_url(base, reference) is None


def test_url_host_of_a_malformed_url_is_empty() -> None:
    assert url_host("https://Docs.X.dev/a") == "docs.x.dev"
    assert url_host("http://[your-host]/a") == ""
    assert url_host("/relative") == ""


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("https://example.com:443/x", "https://example.com/x"),
        ("http://example.com:80/x", "http://example.com/x"),
        ("https://user@example.com/x", "https://example.com/x"),
    ],
)
def test_default_ports_and_user_info_are_no_part_of_the_key(a: str, b: str) -> None:
    from scholar_lens.domain.urls import normalize_url

    assert normalize_url(a) == normalize_url(b)
    assert normalize_url("https://example.com:8443/x") != normalize_url(b)


@pytest.mark.parametrize(
    ("url", "key"),
    [
        ("https://x.io/api?lang=ko", "https://x.io/api"),
        ("https://x.io/api?tabs=python&id=2", "https://x.io/api?id=2"),
        (
            "https://x.io/w/index.php?title=Install",
            "https://x.io/w/index.php?title=Install",
        ),
    ],
)
def test_a_variant_query_is_no_part_of_the_key(url: str, key: str) -> None:
    assert normalize_url(url) == key
