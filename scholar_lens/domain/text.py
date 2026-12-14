"""Plain-text helpers."""

from __future__ import annotations

import re
from typing import Any

_ABBREVIATIONS = re.compile(r"\b(?:e\.g|i\.e|et al|vs|cf|etc)\.$", re.IGNORECASE)


def first_sentence(text: str) -> str:
    """``text`` up to its first sentence end (``.!?。`` before whitespace),
    not counting abbreviations such as "e.g." or "et al."; all of ``text``
    when it has none."""
    for match in re.finditer(r"[.!?。](?=\s)", text):
        if not _ABBREVIATIONS.search(text[: match.end()]):
            return text[: match.end()]
    return text


# The yes/no and missing-value answers the prompts ask for.
_AFFIRMATIVE = frozenset({"y", "yes"})


# "Unknown" is what ``paper_source`` sets for a source without authors.
_PLACEHOLDER = frozenset({"n/a", "unknown", "none", "not specified"})


def _bare(value: str) -> str:
    return value.strip().rstrip(".").strip().lower()


def is_affirmative(value: str | None) -> bool:
    """Whether an LLM yes/no field ("y or n", "yes or no") means "yes"; case,
    surrounding space and a trailing period are ignored. Anything else (incl.
    None) is no."""
    return value is not None and _bare(value) in _AFFIRMATIVE


def is_placeholder(value: str | None) -> bool:
    """Whether a value is empty or a missing-value marker (N/A, Unknown, None,
    Not specified), with or without a trailing period."""
    return not value or _bare(value) in _PLACEHOLDER


def parse_quality_score(raw: Any) -> int:
    """The evaluator's 0-100 score: the first integer of its
    ``<quality_score>`` tag body, so "85", "85/100" or "Score: 85" read 85.

    Shared by the review and tech-guide evaluate-and-revise loops. The result
    is clamped to 0-100; a non-numeric value reads 0, which forces another
    attempt rather than crashing.
    """
    match = re.search(r"\d+", str(raw if raw is not None else ""))
    return max(0, min(100, int(match.group()))) if match else 0


_NONE_ANSWERS = {
    "none",
    "n/a",
    "nothing missing",
    "없음",
    "해당 없음",
    "없습니다",
    "",
}


def _bare_answer(item: str) -> str:
    """``item`` without list numbering, emphasis, punctuation, a trailing
    dash or parenthetical ("1. None —", "none (all covered)" → "none")."""
    bare = re.sub(r"^\d+[.)]\s*", "", item.lower())
    bare = re.sub(r"\s*(?:\([^)]*\)|[-—–]+)\s*$", "", bare)
    # "None — all items are covered", "없음: 모두 반영됨"
    bare = re.sub(r"^(none|n/a|없음|해당 없음)\s*[-—–:].*$", r"\1", bare)
    return bare.strip("\"'`()[]{}.!;。*_ ")


def parse_lines(raw: str | None) -> list[str]:
    """Non-empty bullet/plain lines of a tag body ("none" means empty, with or
    without trailing punctuation)."""
    lines = []
    for line in (raw or "").splitlines():
        item = line.strip().lstrip("-*•").strip()
        if item and _bare_answer(item) not in _NONE_ANSWERS:
            lines.append(item)
    return lines


def tag_body(raw: str, tag: str) -> str | None:
    """Raw body of the last ``<tag>…</tag>`` in ``raw`` (no unescaping)."""
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>", raw or "", re.DOTALL)
    return matches[-1] if matches else None


def escape_yaml_double_quoted(value: str) -> str:
    """Escape a string for use inside a double-quoted YAML scalar (``"..."``).

    arXiv/LLM-extracted titles routinely carry raw LaTeX (``\\mathcal``,
    ``\\nabla``, accented ``\\"o``). A double-quoted YAML scalar treats ``\\`` as
    an escape introducer, so an unescaped backslash either aborts the Jekyll/
    kramdown build (``\\mathcal`` -> unknown-escape ScannerError) or silently
    corrupts the value (``\\nabla`` -> literal newline). Escape backslashes FIRST,
    then double quotes, then the control chars YAML would otherwise mangle.
    """
    value = value.replace("\\", "\\\\").replace('"', '\\"')
    value = value.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    return value


def clip(text: str, limit: int = 300) -> str:
    """``text`` (whitespace folded) within ``limit`` characters for a note:
    cut after the last sentence end, else the last space, inside the limit,
    and marked with "…"; whole when it fits."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[: limit - 1]
    ends = [head.rfind(mark) for mark in (". ", "; ", "? ", "! ")]
    cut = max(ends)
    if cut >= limit // 2:
        return head[: cut + 1].rstrip() + " …"
    space = head.rfind(" ")
    return (head[:space] if space >= limit // 2 else head).rstrip() + "…"


# What an error message may carry that a public PR must not show, in the
# order they are replaced: credentials in a URL, secret query parameters,
# keys and tokens, local and bucket locations, ARNs and account ids.
_TRAILING = ".,;:)]}'\""
_SECRET_PARAM = r"[^=&\s#]*(?:token|signature|secret|key|credential|password)[^=&\s#]*"
_PATH_TAIL = r"[^\s'\"<>|]*"
_LOCAL_ROOTS = (
    "Users|home|root|tmp|private|var|opt|mnt|Volumes|srv|app|workspace|usr|etc"
)
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # scheme://user:password@host
    (
        re.compile(r"\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@", re.I),
        r"\1<credentials>@",
    ),
    (re.compile(rf"([?&]{_SECRET_PARAM}=)[^&\s#'\"]+", re.I), r"\1<redacted>"),
    (re.compile(r"\b(aws_secret_access_key\s*[=:]\s*)\S+", re.I), r"\1<redacted>"),
    (re.compile(r"\b(Bearer\s+)[\w.~+/=-]+", re.I), r"\1<redacted>"),
    (re.compile(r"\b(?:gh[pousr]_\w{20,}|github_pat_\w{20,})"), "<token>"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "<access-key>"),
    (re.compile(rf"\bfile://{_PATH_TAIL}", re.I), "<path>"),
    (re.compile(r"\bs3://[^/\s'\"<>]+", re.I), "s3://<bucket>"),
    (re.compile(r"\barn:aws[\w-]*:[^\s'\"()<>,]+"), "<arn>"),
    (re.compile(r"(?<!\d)\d{12}(?!\d)"), "<account>"),
    # C:\x, C:/x, \\server\share
    (re.compile(rf"(?<![\w/\\])[A-Za-z]:[\\/]{_PATH_TAIL}"), "<path>"),
    (re.compile(rf"(?<![\w\\])\\\\[\w.$-]+\\{_PATH_TAIL}"), "<path>"),
    (re.compile(rf"(?<![\w.:/~])/(?:{_LOCAL_ROOTS})/{_PATH_TAIL}"), "<path>"),
    (re.compile(rf"(?<![\w/])~/{_PATH_TAIL}"), "<path>"),
)
_PLACEHOLDERS = ("<path>", "<arn>", "<token>", "<access-key>")


def _redact(pattern: re.Pattern[str], repl: str, text: str) -> str:
    def one(m: re.Match[str]) -> str:
        found = m.group(0)
        if repl in _PLACEHOLDERS:
            # Punctuation after a path or id is the sentence's ("in /x/y:").
            kept = len(found) - len(found.rstrip(_TRAILING))
            return repl + (found[len(found) - kept :] if kept else "")
        return m.expand(repl)

    return pattern.sub(one, text)


def public_text(text: str, limit: int | None = None) -> str:
    """``text`` (one line) as a public PR note may show it: credentials in
    URLs, secret query parameters, GitHub tokens, AWS access keys and
    secrets, bearer tokens, ``file://`` URLs, S3 bucket names, ARNs,
    account ids and absolute local paths (POSIX under the usual roots,
    ``~/``, Windows drive and UNC paths) replaced by placeholders; cut to
    ``limit`` characters when given. A site path (``/assets/x.png``) and
    an ``https`` URL stay."""
    text = " ".join(text.split())
    for pattern, repl in _REDACTIONS:
        text = _redact(pattern, repl, text)
    return clip(text, limit) if limit else text


def public_error(error: BaseException, limit: int = 160) -> str:
    """``error`` for a public note (a PR checklist): its type and a short,
    one-line :func:`public_text` of its message."""
    message = public_text(str(error), limit)
    name = type(error).__name__
    return f"{name}: {message}" if message else name
