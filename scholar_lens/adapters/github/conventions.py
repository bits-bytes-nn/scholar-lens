"""The blog's post conventions and posts, read from GitHub."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

import requests

from scholar_lens.adapters.conventions_file import load_local_conventions
from scholar_lens.domain.conventions import (
    CANONICAL_PATH,
    BlogPost,
    PostConventions,
    parse_blog_post,
)

logger = logging.getLogger(__name__)

_FETCH_TIMEOUT_SECONDS = 20
_FETCH_WORKERS = 4  # stays clear of GitHub's secondary rate limits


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
        text = fetch_blog_conventions(repo_name, branch, token)
    except requests.RequestException as e:
        raise BlogConventionsUnavailableError(
            f"Could not read {CANONICAL_PATH} of {repo_name}@{branch} ({e}). "
            "A run with resources.github.enabled needs the blog's own rules: "
            "retry, or set enabled: false to write with the reference spec."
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
    sub-folders); the posts are then read in parallel. A post that cannot be
    read is skipped, but when most reads fail (rate limit, outage) the call
    raises rather than return a partial list that would mark known tags new.
    """
    api = f"https://api.github.com/repos/{repo_name}"
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    listing = requests.get(
        f"{api}/git/trees/{quote(branch, safe='')}",
        params={"recursive": "1"},
        headers=headers,
        timeout=_FETCH_TIMEOUT_SECONDS,
    )
    listing.raise_for_status()
    tree = listing.json()
    if tree.get("truncated"):
        logger.warning("The blog's file listing is truncated; some posts are missed.")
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
            response = requests.get(
                url, headers=raw_headers, timeout=_FETCH_TIMEOUT_SECONDS
            )
            response.raise_for_status()
            return response.text
        except requests.RequestException:
            return None

    with ThreadPoolExecutor(max_workers=_FETCH_WORKERS) as pool:
        texts = list(pool.map(read, blob_urls))
    if failed := sum(text is None for text in texts):
        if failed * 2 > len(texts):
            raise RuntimeError(f"could not read {failed} of {len(texts)} blog posts")
        logger.warning("Could not read %d of %d blog posts.", failed, len(texts))
    return [
        parse_blog_post(entry["path"], text)
        for entry, text in zip(entries, texts, strict=True)
        if text is not None
    ]
