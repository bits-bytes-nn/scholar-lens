"""``public_text`` and ``public_error``: what a public PR note may show."""

from __future__ import annotations

import pytest

from scholar_lens.domain.publishing import with_review_checklist
from scholar_lens.domain.text import public_error, public_text


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        (
            "User: arn:aws:sts::123456789012:assumed-role/x/y is not authorized",
            "User: <arn> is not authorized",
        ),
        ("account 123456789012 has no access", "account <account> has no access"),
        (
            "No such file: '/Users/me/Projects/scholar-lens/papers/x/repo/a.py'",
            "No such file: '<path>'",
        ),
        ("cannot read ~/work/repo/setup.py", "cannot read <path>"),
        # A trailing colon or period belongs to the sentence.
        ("in /home/runner/work/x.py: bad", "in <path>: bad"),
        ("cloned to /tmp/abc/repo.", "cloned to <path>."),
        ("opened file:///Users/me/a.pdf: no", "opened <path>: no"),
        (r"C:\Users\me\repo\a.py failed", "<path> failed"),
        ("C:/Users/me/repo/a.py failed", "<path> failed"),
        (r"share \\fileserver\team\paper.pdf gone", "share <path> gone"),
        (
            "put s3://my-private-bucket/sl/x.json denied",
            "put s3://<bucket>/sl/x.json denied",
        ),
        (
            "GET https://b.s3.amazonaws.com/k?X-Amz-Credential=AKIA1&X-Amz-Signature=abc&v=2 403",
            "GET https://b.s3.amazonaws.com/k?X-Amz-Credential=<redacted>"
            "&X-Amz-Signature=<redacted>&v=2 403",
        ),
        (
            "url https://x.io/a?api_key=s3cr3t&page=2",
            "url https://x.io/a?api_key=<redacted>&page=2",
        ),
        ("token ghp_" + "a" * 36 + " rejected", "token <token> rejected"),
        ("key AKIAABCDEFGHIJKLMNOP is invalid", "key <access-key> is invalid"),
        (
            "aws_secret_access_key=abc/DEF+123 in env",
            "aws_secret_access_key=<redacted> in env",
        ),
        (
            "header Authorization: Bearer eyJhbGc.x.y failed",
            "header Authorization: Bearer <redacted> failed",
        ),
        (
            "https://bob:hunter2@git.example.com/r.git",
            "https://<credentials>@git.example.com/r.git",
        ),
        # Left alone: public URLs, site paths, small numbers.
        (
            "GET https://github.com/owner/repo/archive.zip failed",
            "GET https://github.com/owner/repo/archive.zip failed",
        ),
        (
            "image /assets/images/x-1.png missing",
            "image /assets/images/x-1.png missing",
        ),
        ("about ~5 files, 3/4 parsed", "about ~5 files, 3/4 parsed"),
    ],
)
def test_secrets_ids_and_local_paths_are_replaced(message: str, shown: str) -> None:
    assert public_text(message) == shown
    assert (
        public_error(RuntimeError(message))
        == f"RuntimeError: {public_text(message, 160)}"
    )


def test_the_message_is_one_short_line_and_an_empty_one_is_the_type() -> None:
    long = public_error(ValueError("word " * 100 + "\nnext line"))
    assert "\n" not in long and len(long) <= len("ValueError: ") + 160
    assert public_error(KeyError()) == "KeyError"


def test_every_pr_checklist_item_is_redacted() -> None:
    body = with_review_checklist(
        "body",
        ["Code index failed at /Users/me/papers/x"],
        blocking=["Denied for arn:aws:iam::123456789012:role/r"],
    )
    assert "/Users/me" not in body and "123456789012" not in body
    assert "- [ ] Denied for <arn>" in body and "failed at <path>" in body
