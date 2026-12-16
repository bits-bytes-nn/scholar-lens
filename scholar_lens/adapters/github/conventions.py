"""The blog's post conventions and posts, read from GitHub."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import quote

import requests
import tenacity

from scholar_lens.adapters.conventions_file import load_local_conventions
from scholar_lens.adapters.retry import backoff_wait, is_transient_error
from scholar_lens.domain.conventions import (
    CANONICAL_PATH,
    BlogPost,
    PostConventions,
    parse_blog_post,
)

logger = logging.getLogger(__name__)

_FETCH_TIMEOUT_SECONDS = 20
_FETCH_WORKERS = 4  # stays clear of GitHub's secondary rate limits
# Reads of the spec: a transient failure (connection, timeout, 429, 5xx) is
# asked again, with backoff, before the run gives up.
_FETCH_ATTEMPTS = 3
_FETCH_BACKOFF_SECONDS = 2.0
_FETCH_BACKOFF_CAP_SECONDS = 10.0


def fetch_blog_conventions(
    repo_name: str, branch: str, token: str | None
) -> str | None:
    """Raw text of the blog's canonical file, or None when it does not exist."""
    headers = {"Accept": "application/vnd.github.raw+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        f"https://api.github.com/repos/{repo_name}/contents/{CANONICAL_PATH}",
        params={"ref": branch},
        headers=headers,
        timeout=_FETCH_TIMEOUT_SECONDS,
    )
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.text


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def _fetch_with_retries(repo_name: str, branch: str, token: str | None) -> str | None:
    """:func:`fetch_blog_conventions`, a transient failure asked again up to
    ``_FETCH_ATTEMPTS`` times in all (a 401, 403 or other refusal is not)."""
    retrying = tenacity.Retrying(
        retry=tenacity.retry_if_exception(is_transient_error),
        stop=tenacity.stop_after_attempt(_FETCH_ATTEMPTS),
        wait=backoff_wait(_FETCH_BACKOFF_SECONDS, _FETCH_BACKOFF_CAP_SECONDS),
        sleep=lambda seconds: _sleep(seconds),
        before_sleep=lambda state: logger.warning(
            "Reading %s of %s failed (attempt %d); retrying.",
            CANONICAL_PATH,
            repo_name,
            state.attempt_number,
        ),
        reraise=True,
    )
    return retrying(lambda: fetch_blog_conventions(repo_name, branch, token))


def _unavailable_hint(error: requests.RequestException, token: str | None) -> str:
    """What to do about a spec that could not be read."""
    response = error.response
    status = response.status_code if response is not None else None
    if status in (401, 403):
        assert response is not None
        if response.headers.get("X-RateLimit-Remaining") == "0":
            limit = "GitHub's API rate limit is used up"
            if not token:
                limit += " (60 requests an hour without a token: set GITHUB_TOKEN)"
            return f"{limit}; retry after it resets"
        if not token:
            return (
                "GitHub refused the request and GITHUB_TOKEN is not set: set it "
                "(a private blog needs it) and check resources.github.repo_name"
            )
        return (
            "GitHub refused the request: check GITHUB_TOKEN (its access to the "
            "repository's contents) and resources.github.repo_name"
        )
    if is_transient_error(error):
        return (
            f"it failed {_FETCH_ATTEMPTS} times: retry the run later, or set "
            "resources.github.enabled: false to write with the reference spec"
        )
    return "check resources.github.repo_name and base_branch"


class MissingBlogConventionsError(ValueError):
    """The configured blog has no ``_data/post_conventions.yml``: there is no
    spec to write and check its posts against."""


class BlogConventionsUnavailableError(RuntimeError):
    """The configured blog's ``_data/post_conventions.yml`` could not be read
    (network, rate limit, outage): the run cannot know the blog's rules."""


def load_conventions(
    *,
    repo_name: str | None,
    branch: str,
    token: str | None,
    use_blog: bool,
) -> PostConventions:
    """The blog's rules (its ``_data/post_conventions.yml``) when GitHub is
    used, else the reference spec (``assets/post_conventions.yml``).

    The reference spec describes another blog, so a run with GitHub enabled
    never falls back to it: a blog without the file raises
    :class:`MissingBlogConventionsError`, one that cannot be read
    :class:`BlogConventionsUnavailableError` (its pull request would fail
    too).
    """
    local = load_local_conventions()
    if not (use_blog and repo_name):
        return local
    try:
        text = _fetch_with_retries(repo_name, branch, token)
    except requests.RequestException as e:
        raise BlogConventionsUnavailableError(
            f"Could not read {CANONICAL_PATH} of {repo_name}@{branch} ({e}); "
            f"a run with resources.github.enabled needs the blog's own rules: "
            f"{_unavailable_hint(e, token)}."
        ) from e
    if text is None:
        raise MissingBlogConventionsError(
            f"{repo_name}@{branch} has no {CANONICAL_PATH} (or the GitHub token "
            f"cannot read the repository). Copy assets/post_conventions.yml to "
            f"{CANONICAL_PATH} in your blog and edit it to your blog's "
            "categories, covers and tags (docs/getting-started.md)."
        )
    blog = PostConventions.from_yaml(text)
    if blog != local:
        logger.info(
            "Following %s@%s's post conventions (they differ from the "
            "reference spec).",
            repo_name,
            branch,
        )
    return blog


def fetch_blog_posts(repo_name: str, branch: str, token: str | None) -> list[BlogPost]:
    """The front matter of every post on the blog's ``branch``: the tags a
    new post should reuse before inventing one, and the descriptions and
    translation ids it must not clash with.

    One recursive tree listing finds every post under ``_posts/`` (also in
    sub-folders); the posts are then read in parallel. Each request retries
    a transient failure; a post still unread makes the call raise rather than
    return a partial list (known tags marked new, a replaced post missed).
    """
    api = f"https://api.github.com/repos/{repo_name}"
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def get(url: str, **kwargs: Any) -> requests.Response:
        """One GET, a transient failure asked again like the spec's read."""

        def once() -> requests.Response:
            response = requests.get(url, timeout=_FETCH_TIMEOUT_SECONDS, **kwargs)
            response.raise_for_status()
            return response

        return tenacity.Retrying(
            retry=tenacity.retry_if_exception(is_transient_error),
            stop=tenacity.stop_after_attempt(_FETCH_ATTEMPTS),
            wait=backoff_wait(_FETCH_BACKOFF_SECONDS, _FETCH_BACKOFF_CAP_SECONDS),
            sleep=lambda seconds: _sleep(seconds),
            reraise=True,
        )(once)

    tree = get(
        f"{api}/git/trees/{quote(branch, safe='')}",
        params={"recursive": "1"},
        headers=headers,
    ).json()
    if tree.get("truncated"):
        # Like an unread post: the missing ones could hold the replaced post.
        raise RuntimeError("the blog's file listing is truncated")
    entries = [
        entry
        for entry in tree.get("tree", [])
        if entry.get("type") == "blob"
        and entry.get("path", "").startswith("_posts/")
        and entry["path"].endswith(".md")
    ]
    blob_urls = [f"{api}/git/blobs/{entry['sha']}" for entry in entries]
    raw_headers = {**headers, "Accept": "application/vnd.github.raw+json"}

    def read(url: str) -> str | None:
        try:
            return get(url, headers=raw_headers).text
        except requests.RequestException:
            return None

    with ThreadPoolExecutor(max_workers=_FETCH_WORKERS) as pool:
        texts = list(pool.map(read, blob_urls))
    if failed := sum(text is None for text in texts):
        # A partial list could miss the very post a rerun replaces, which
        # would then be written as a second copy: no list instead.
        raise RuntimeError(f"could not read {failed} of {len(texts)} blog posts")
    return [
        parse_blog_post(entry["path"], text)
        for entry, text in zip(entries, texts, strict=True)
        if text is not None
    ]
