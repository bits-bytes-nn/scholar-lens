"""``public_error``: an error as a public PR note may show it."""

from __future__ import annotations

import pytest

from scholar_lens.domain.text import public_error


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
        (
            "GET https://github.com/owner/repo/archive.zip failed",
            "GET https://github.com/owner/repo/archive.zip failed",
        ),
        ("about ~5 files, 3/4 parsed", "about ~5 files, 3/4 parsed"),
    ],
)
def test_ids_and_local_paths_are_replaced(message: str, shown: str) -> None:
    assert public_error(RuntimeError(message)) == f"RuntimeError: {shown}"


def test_the_message_is_one_short_line_and_an_empty_one_is_the_type() -> None:
    long = public_error(ValueError("word " * 100 + "\nnext line"))
    assert "\n" not in long and len(long) <= len("ValueError: ") + 160
    assert public_error(KeyError()) == "KeyError"
