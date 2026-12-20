"""Plain-text helpers."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

# Abbreviations that a sentence goes on after ("vs. 86.4", "e.g. LoRA", "Hu
# et al. show"); "etc." ends one when a Latin capital follows ("… etc. The
# next"): a Korean sentence never ends on it, and a capital after "et al." is
# most often a name ("Hu et al. LoRA").
_ABBREVIATIONS = re.compile(r"(?<![\w.])(?:[eE]\.g|[iI]\.e|et al|[vV]s|[cC]f|etc)\.$")
_ENDS_ON = re.compile(r"(?<![\w.])etc\.$")
_SENTENCE_GAP = re.compile(r"(?<=[.!?。])\s+")
# Long enough for the longest abbreviation before a gap.
_LOOKBACK = 8


def split_sentences(text: str) -> list[str]:
    """``text`` split at each sentence end (``.!?。`` before whitespace, the
    whitespace dropped), not after an abbreviation such as "vs.", "e.g." or
    "et al.": the one sentence rule of the prose checks. Pieces are as
    written; ``[text]`` when it has no sentence end."""
    pieces, start = [], 0
    for gap in _sentence_ends(text):
        pieces.append(text[start : gap.start()])
        start = gap.end()
    pieces.append(text[start:])
    return pieces


def _sentence_ends(text: str) -> Iterator[re.Match[str]]:
    """The whitespace runs that end a sentence of ``text``, in order."""
    for gap in _SENTENCE_GAP.finditer(text):
        before = text[max(0, gap.start() - _LOOKBACK) : gap.start()]
        if _ABBREVIATIONS.search(before):
            following = text[gap.end() : gap.end() + 1]
            ends = _ENDS_ON.search(before) and "A" <= following <= "Z"
            if not ends:
                continue
        yield gap


def first_sentence(text: str) -> str:
    """``text`` up to its first sentence end (:func:`split_sentences`); all
    of ``text`` when it has none."""
    gap = next(_sentence_ends(text), None)
    return text if gap is None else text[: gap.start()]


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


def withdraws_itself(item: str) -> bool:
    """Whether a checker's item ends by answering itself "none" after its
    arrow ("… → none", "… → 없음"): the format's own word for no defect, so
    the item reports nothing to fix."""
    _, arrow, answer = item.rpartition("→")
    return bool(arrow) and _bare_answer(answer.strip()) in _NONE_ANSWERS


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
# order they are replaced: credentials in a URL, secret parameters and
# headers, keys and tokens, bucket names, ARNs, account ids, and paths that
# name a user. Placeholders are bracketed, not <tags>, so GitHub's Markdown
# shows them. Every run is bounded, so no input backtracks for long.
_SECRET_NAMES = (
    r"api[_-]?key|access[_-]?key|key|token|access[_-]?token|refresh[_-]?token|"
    r"id[_-]?token|private[_-]?token|client[_-]?secret|auth|signature|sig|"
    r"secret|password|credential|x-amz-[a-z-]{1,40}"
)
_JSON_SECRETS = (
    r"SecretAccessKey|SessionToken|secret_access_key|password|token|"
    r"access_token|refresh_token|id_token|client_secret|api_key"
)
# The start of a path that names a user (after a quote, a space or a colon).
_USER_PATH = r"(?:/(?:Users|home|root)/|~/|[A-Za-z]:[\\/]Users[\\/]|\\\\)"
# A path runs to whitespace, a quote, a backtick or a closing bracket, so a
# code span or a parenthesis around it survives.
_PATH_CHARS = r"[^\s'\"`<>|()\[\]{}]{0,512}"
_TRAILING = ".,;:!?"
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # scheme://user:password@host
    (
        re.compile(
            r"\b([a-z][a-z0-9+.-]{0,20}://)[^/\s:@]{1,256}:[^/\s@]{1,256}@", re.I
        ),
        r"\1[credentials]@",
    ),
    (
        re.compile(rf"([?&](?:{_SECRET_NAMES})=)[^&\s#'\"`]{{1,1024}}", re.I),
        r"\1[redacted]",
    ),
    (
        re.compile(
            rf"(\"(?:{_JSON_SECRETS})\"\s{{0,4}}:\s{{0,4}}\")[^\"]{{1,2048}}",
            re.I,
        ),
        r"\1[redacted]",
    ),
    (
        re.compile(r"\b(x-amz-security-token\s{0,4}:\s{0,4})\S{1,4096}", re.I),
        r"\1[redacted]",
    ),
    (
        re.compile(r"\b(aws_secret_access_key\s{0,4}[=:]\s{0,4})\S{1,256}", re.I),
        r"\1[redacted]",
    ),
    (
        re.compile(
            r"\b(Authorization\s{0,4}:\s{0,4}(?:token|Basic)\s{1,4})\S{1,4096}", re.I
        ),
        r"\1[redacted]",
    ),
    (re.compile(r"\b(Bearer\s{1,4})[A-Za-z0-9._~+/=-]{20,4096}"), r"\1[redacted]"),
    (re.compile(r"\b(?:gh[pousr]_\w{20,255}|github_pat_\w{20,255})"), "[token]"),
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[access-key]"),
    (re.compile(rf"\bfile://{_PATH_CHARS}", re.I), "[path]"),
    (re.compile(r"\bs3://[^/\s'\"`<>()]{1,255}", re.I), "s3://[bucket]"),
    # <bucket>.s3.amazonaws.com, <bucket>.s3.<region>.amazonaws.com, -s3-
    (
        re.compile(
            r"\b[a-z0-9][a-z0-9.-]{1,61}[a-z0-9](\.s3[.-](?:[a-z0-9-]{1,30}\.){0,3}"
            r"amazonaws\.com)",
            re.I,
        ),
        r"[bucket]\1",
    ),
    # Path-style: https://s3[.<region>].amazonaws.com/<bucket>/key
    (
        re.compile(
            r"(//s3(?:[.-][a-z0-9-]{1,30}){0,3}\.amazonaws\.com/)[^/\s?#'\"`<>()]{1,255}",
            re.I,
        ),
        r"\1[bucket]",
    ),
    (re.compile(r"\barn:aws[\w-]{0,20}:[^\s'\"`()<>,\[\]]{1,512}"), "[arn]"),
    (re.compile(r"(?<!\d)\d{12}(?!\d)"), "[account]"),
    # Paths that name a user: /Users/x, /home/x, /root, ~/x, C:\Users\x, UNC.
    # Quoted, a path may hold spaces: it runs to the closing quote.
    (re.compile(rf"(['\"])({_USER_PATH}[^'\"\n]{{0,512}})(?=\1)", re.I), r"\1[path]"),
    (re.compile(rf"(?<![\w/\\])[A-Za-z]:[\\/]Users[\\/]{_PATH_CHARS}", re.I), "[path]"),
    (re.compile(rf"(?<![\w./~])/(?:Users|home|root)/{_PATH_CHARS}"), "[path]"),
    (re.compile(rf"(?<![\w/])~/{_PATH_CHARS}"), "[path]"),
    (re.compile(rf"(?<![\w\\])\\\\[\w.$-]{{1,255}}\\{_PATH_CHARS}"), "[path]"),
)
_PLACEHOLDERS = ("[path]", "[arn]")


def _redact(pattern: re.Pattern[str], repl: str, text: str) -> str:
    def one(m: re.Match[str]) -> str:
        found = m.group(0)
        if repl in _PLACEHOLDERS:
            # Punctuation after a path or an ARN is the sentence's ("in /x:").
            kept = len(found) - len(found.rstrip(_TRAILING))
            return repl + found[len(found) - kept :]
        return m.expand(repl)

    return pattern.sub(one, text)


# "[path](x)" would render as a link: a space keeps the placeholder text
# (no backslash or invisible character in a plain-text copy).
_LINKED = re.compile(
    r"(\[(?:path|arn|account|redacted|token|access-key|credentials|bucket)\])(?=[(\[])"
)


def public_text(text: str, limit: int | None = None) -> str:
    """``text`` (one line) as a public PR note may show it, for a note built
    from an error or failure message: credentials in URLs, secret query
    parameters and headers, GitHub tokens, AWS access keys and secrets,
    bearer tokens, ``file://`` URLs, S3 bucket names (``s3://`` and
    virtual-hosted), ARNs, account ids and paths that name a user (under
    ``/Users``, ``/home``, ``/root``, ``~/``, a drive's ``Users``, UNC)
    replaced by bracketed placeholders; cut to ``limit`` characters when
    given. Not for notes that quote the post or the sources: their text is
    content, and an ARN or path in it may be an example."""
    text = " ".join(text.split())
    for pattern, repl in _REDACTIONS:
        text = _redact(pattern, repl, text)
    text = _LINKED.sub(r"\1 ", text)
    return clip(text, limit) if limit else text


def public_error(error: BaseException, limit: int = 160) -> str:
    """``error`` for a public note (a PR checklist): its type and a short,
    one-line :func:`public_text` of its message."""
    message = public_text(str(error), limit)
    name = type(error).__name__
    return f"{name}: {message}" if message else name
