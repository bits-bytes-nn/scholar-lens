"""Run notes built from a failure message are redacted where they are built."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from scholar_lens.adapters.scholarly.survey_documents import _reason
from scholar_lens.application.run import RunContext


def test_a_blog_listing_failure_is_redacted_for_its_note() -> None:
    context: Any = RunContext.__new__(RunContext)
    context.blog_posts = None
    context.blog = MagicMock()
    context.blog.posts.side_effect = OSError(
        "cannot read /Users/me/blog/_posts: denied for arn:aws:iam::123456789012:role/r"
    )
    assert context.require_blog_posts() == []
    assert context.blog_listing_error == "OSError: cannot read [path]: denied for [arn]"


def test_an_arxiv_fetch_reason_is_redacted() -> None:
    error = RuntimeError("fetch failed")
    error.__cause__ = OSError("proxy https://bob:pw@proxy.corp:8080 refused")
    assert (
        _reason(error) == "OSError: proxy https://[credentials]@proxy.corp:8080 refused"
    )
