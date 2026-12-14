"""``public_text`` and ``public_error``: what a public PR note built from an
error message may show."""

from __future__ import annotations

import time

import pytest

from scholar_lens.domain.publishing import with_review_checklist
from scholar_lens.domain.text import public_error, public_text


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        (
            "User: arn:aws:sts::123456789012:assumed-role/x/y is not authorized",
            "User: [arn] is not authorized",
        ),
        ("account 123456789012 has no access", "account [account] has no access"),
        (
            "No such file: '/Users/me/Projects/scholar-lens/papers/x/repo/a.py'",
            "No such file: '[path]'",
        ),
        ("cannot read ~/work/repo/setup.py", "cannot read [path]"),
        # A trailing colon or period belongs to the sentence.
        ("in /home/runner/work/x.py: bad", "in [path]: bad"),
        ("cloned to /root/abc/repo.", "cloned to [path]."),
        ("opened file:///Users/me/a.pdf: no", "opened [path]: no"),
        # A code span or parenthesis around a path survives.
        ("at `/Users/me/a.py` line 3", "at `[path]` line 3"),
        ("(see /home/me/log.txt)", "(see [path])"),
        (r"C:\Users\me\repo\a.py failed", "[path] failed"),
        ("C:/Users/me/repo/a.py failed", "[path] failed"),
        (r"share \\fileserver\team\paper.pdf gone", "share [path] gone"),
        (
            "put s3://my-private-bucket/sl/x.json denied",
            "put s3://[bucket]/sl/x.json denied",
        ),
        (
            "GET https://my-bucket.s3.ap-northeast-2.amazonaws.com/k 403",
            "GET https://[bucket].s3.ap-northeast-2.amazonaws.com/k 403",
        ),
        (
            "GET https://my.bucket.s3-us-west-2.amazonaws.com/k 403",
            "GET https://[bucket].s3-us-west-2.amazonaws.com/k 403",
        ),
        (
            "GET https://s3.amazonaws.com/k?X-Amz-Credential=AKIA1&X-Amz-Signature=abc&v=2",
            # Path-style: the first segment is the bucket.
            "GET https://s3.amazonaws.com/[bucket]?X-Amz-Credential=[redacted]"
            "&X-Amz-Signature=[redacted]&v=2",
        ),
        (
            "url https://x.io/a?api_key=s3cr3t&page=2&sig=abc",
            "url https://x.io/a?api_key=[redacted]&page=2&sig=[redacted]",
        ),
        ("token ghp_" + "a" * 36 + " rejected", "token [token] rejected"),
        ("key AKIAABCDEFGHIJKLMNOP is invalid", "key [access-key] is invalid"),
        (
            "aws_secret_access_key=abc/DEF+123 in env",
            "aws_secret_access_key=[redacted] in env",
        ),
        (
            'body {"SecretAccessKey": "wJalrXUtnFEMI/K7MDENG", "Expiration": 1}',
            'body {"SecretAccessKey": "[redacted]", "Expiration": 1}',
        ),
        (
            "header x-amz-security-token: IQoJb3JpZ2luX2VjE sent",
            "header x-amz-security-token: [redacted] sent",
        ),
        (
            "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIx.abc failed",
            "Authorization: Bearer [redacted] failed",
        ),
        (
            "https://bob:hunter2@git.example.com/r.git",
            "https://[credentials]@git.example.com/r.git",
        ),
        (
            "GET https://s3.ap-northeast-2.amazonaws.com/my-bucket/sl/x.json 403",
            "GET https://s3.ap-northeast-2.amazonaws.com/[bucket]/sl/x.json 403",
        ),
        (
            "POST /token?client_secret=abc&refresh_token=def&grant=x",
            "POST /token?client_secret=[redacted]&refresh_token=[redacted]&grant=x",
        ),
        (
            "callback ?id_token=eyJ&private_token=glpat-x&auth=s3cr3t",
            "callback ?id_token=[redacted]&private_token=[redacted]&auth=[redacted]",
        ),
        (
            "Authorization: token ghx_abc123 rejected",
            "Authorization: token [redacted] rejected",
        ),
        (
            "Authorization: Basic Ym9iOmh1bnRlcjI= failed",
            "Authorization: Basic [redacted] failed",
        ),
        (
            'body {"password": "hunter2", "token": "abc", "user": "bob"}',
            'body {"password": "[redacted]", "token": "[redacted]", "user": "bob"}',
        ),
        # A quoted path may hold spaces; a path may follow a colon.
        ("open '/Users/Jane Doe/My Papers/x.pdf' failed", "open '[path]' failed"),
        ('open "C:\\Users\\Jane Doe\\a.py" failed', 'open "[path]" failed'),
        ("error:/home/me/x.py bad", "error:[path] bad"),
        # A placeholder never runs into a Markdown link.
        ("at /Users/me/a.py(3) failed", "at [path] (3) failed"),
        # Left alone: public URLs, other parameters, short "Bearer" words,
        # system paths, site paths, small numbers.
        (
            "GET https://github.com/owner/repo/archive.zip?monkey=1&tokenizer=x failed",
            "GET https://github.com/owner/repo/archive.zip?monkey=1&tokenizer=x failed",
        ),
        ("the Bearer scheme is used", "the Bearer scheme is used"),
        (
            "wrote /tmp/x/out.json and /opt/ml/model",
            "wrote /tmp/x/out.json and /opt/ml/model",
        ),
        (
            "image /assets/images/x-1.png missing",
            "image /assets/images/x-1.png missing",
        ),
        ("about ~5 files, 3/4 parsed", "about ~5 files, 3/4 parsed"),
    ],
)
def test_secrets_ids_and_user_paths_are_replaced(message: str, shown: str) -> None:
    assert public_text(message) == shown
    assert (
        public_error(RuntimeError(message))
        == f"RuntimeError: {public_text(message, 160)}"
    )


def test_the_message_is_one_short_line_and_an_empty_one_is_the_type() -> None:
    long = public_error(ValueError("word " * 100 + "\nnext line"))
    assert "\n" not in long and len(long) <= len("ValueError: ") + 160
    assert public_error(KeyError()) == "KeyError"


@pytest.mark.parametrize(
    "hostile",
    [
        "?" + "a" * 10_000,
        "?" + "key" * 3_400 + "=",
        "&" * 10_000,
        "https://" + "a:" * 5_000,
        "/Users/" + "/" * 10_000,
        "Bearer " + "a" * 10_000 + "!",
        "x" * 5_000 + ".s3." + "a-" * 2_500,
    ],
)
def test_adversarial_input_is_redacted_fast(hostile: str) -> None:
    started = time.perf_counter()
    public_text(hostile)
    assert time.perf_counter() - started < 0.5


def test_ordinary_notes_reach_the_checklist_unchanged() -> None:
    """Notes that quote the post or its sources are content: an example ARN,
    account id or path in them stays."""
    note = (
        "Section 'IAM': the claim check objects to 'arn:aws:iam::123456789012:"
        "role/Example' and `/home/sagemaker-user/opt/ml/model` (unsupported)"
    )
    body = with_review_checklist("body", [note], blocking=[note])
    assert body.count(f"- [ ] {note}") == 2


def test_placeholders_are_text_in_rendered_markdown() -> None:
    """GitHub drops a <tag> it does not know: placeholders must render."""
    markdown_it = pytest.importorskip("markdown_it")
    note = public_error(
        RuntimeError(
            "denied for arn:aws:iam::123456789012:role/r at /Users/me/a.py "
            "and s3://bucket/key?X-Amz-Signature=abc"
        )
    )
    tokens = markdown_it.MarkdownIt().parse(with_review_checklist("b", [note]))
    inline = [c for t in tokens for c in (t.children or [])]
    assert not [c for c in inline if c.type == "html_inline"]
    text = "".join(c.content for c in inline if c.type == "text")
    for placeholder in ("[arn]", "[path]", "s3://[bucket]", "[redacted]"):
        assert placeholder in text


def test_a_placeholder_before_a_parenthesis_is_no_link() -> None:
    markdown_it = pytest.importorskip("markdown_it")
    note = public_error(RuntimeError("at /Users/me/a.py(https://x.io) and [arn](y)"))
    tokens = markdown_it.MarkdownIt().parse(with_review_checklist("b", [note]))
    inline = [c for t in tokens for c in (t.children or [])]
    assert not [c for c in inline if c.type == "link_open"]
    assert "[path] (https://x.io)" in "".join(c.content for c in inline)
