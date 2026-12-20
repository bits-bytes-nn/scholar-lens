"""URL keys and joins that never raise: a crawled page or a model's answer
may hold a malformed URL (``http://[your-host]:8000/v1``), and one such link
must not end the run."""

from urllib.parse import SplitResult, urljoin, urlsplit

# Query parameters that only track a visit: they never select the page.
_TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "gbraid",
        "wbraid",
        "msclkid",
        "yclid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "_ga",
        "_gl",
    }
)


# Query parameters that pick a variant of the same page (its language or
# tab), not another page; a query that selects the page itself
# (``index.php?title=Install``, ``viewpage.action?pageId=1``) is kept.
_VARIANT_PARAMS = frozenset({"lang", "language", "hl", "locale", "tab", "tabs"})


def _ignored(name: str) -> bool:
    name = name.lower()
    return (
        name.startswith("utm_") or name in _TRACKING_PARAMS or name in _VARIANT_PARAMS
    )


def canonical_query(query: str) -> str:
    """``query`` with its tracking parameters (``utm_*``, ``fbclid`` …), the
    ones that only pick a variant of the page (``lang``, ``tabs`` …) and
    empty parts left out and the rest sorted, each part as written: what
    selects the page (``?id=A``), whatever the order, campaign or language."""
    parts = [p for p in query.split("&") if p and not _ignored(p.split("=")[0])]
    return "&".join(sorted(parts))


_DEFAULT_PORTS = {"http": ":80", "https": ":443"}


def normalize_url(url: str) -> str:
    """Dedup key of a URL: the scheme and host lower-cased (no user info,
    no default port), the path as written (without a trailing slash), then
    :func:`canonical_query`; the fragment is left out. A URL that cannot be
    parsed is its own key.

    Args:
        url: The URL.

    Returns:
        The key (``https://x.com/forum?id=A``).
    """
    parsed = split_url(url)
    if parsed is None:
        return url
    scheme = parsed.scheme.lower()
    host = parsed.netloc.rpartition("@")[2].lower()
    host = host.removesuffix(_DEFAULT_PORTS.get(scheme, "\0"))
    base = f"{scheme}://{host}{parsed.path}"
    query = canonical_query(parsed.query)
    return base.rstrip("/") + (f"?{query}" if query else "")


def join_url(base: str, reference: str) -> str | None:
    """``reference`` resolved against ``base`` (``urljoin``), or None when
    either is not a URL ``urllib`` can parse (an unclosed or non-IP bracketed
    host).

    Args:
        base: The URL of the page the reference is on.
        reference: A link target, relative or absolute.

    Returns:
        The absolute URL, or None.
    """
    try:
        return urljoin(base, reference)
    except ValueError:
        return None


def split_url(url: str) -> SplitResult | None:
    """``urlsplit(url)``, or None when ``urllib`` cannot parse it."""
    try:
        return urlsplit(url)
    except ValueError:
        return None


def url_host(url: str) -> str:
    """The lower-cased host of ``url``; "" when it has none or cannot be
    parsed (a search backend's malformed result)."""
    parsed = split_url(url)
    return (parsed.hostname or "") if parsed else ""
