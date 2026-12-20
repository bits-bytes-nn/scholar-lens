"""Whether a checker's finding still applies after the text it quotes was
edited.

A section checker quotes the passage each defect refers to, and the TL;DR
claim check copies the sentence it disputes. Once an edit pass has run, a
finding whose quoted text is gone from the result was acted on; a finding
that quotes nothing from the checked text (it quotes the paper, or nothing)
cannot be settled this way and stays open. The rule reads "acted on", not
"fixed": an edit that rewords the passage for another reason (a gloss added
inside it) also settles the finding.
"""

from __future__ import annotations

import logging
import re

from scholar_lens.domain.markdown.math import fence_roles, inline_math_spans
from scholar_lens.domain.text import split_sentences

logger = logging.getLogger(__name__)

# A double-quoted span (backslash escapes allowed) or a curly-quoted one.
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)+)"|“([^”]+)”')
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
# Shorter fragments ("a", "그") match by chance anywhere.
_MIN_FRAGMENT = 6


# Markup an edit may add or drop without touching the words: emphasis, code
# and math marks, and a link's target. Dropping a mark on both sides only
# makes more text match, so it never settles a finding wrongly.
_LINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_MARKS = re.compile(r"[*_`$]")


def squash(text: str) -> str:
    """``text``'s words: whitespace folded; emphasis, code and math marks
    and link targets dropped (on both sides of a comparison)."""
    return " ".join(_MARKS.sub("", _LINK.sub(r"\1", text)).split())


def _fragments(span: str) -> list[str]:
    parts = (squash(p) for p in _ELLIPSIS.split(span.replace('\\"', '"')))
    return [p for p in parts if len(p) >= _MIN_FRAGMENT]


def quoted_passages(finding: str, checked: str) -> list[list[str]]:
    """The passages ``finding`` quotes from ``checked``: each quoted span
    split at its ellipses, kept only when every fragment is in ``checked``
    (whitespace folded), so a quote of the paper is not one."""
    text = squash(checked)
    passages: list[list[str]] = []
    for match in _QUOTED.finditer(finding):
        fragments = _fragments(match.group(1) or match.group(2))
        if fragments and all(f in text for f in fragments):
            passages.append(fragments)
    return passages


def gone_after_edit(passages: list[list[str]], edited: str) -> bool:
    """Whether none of ``passages`` is still whole in ``edited``; False when
    there is nothing to look for."""
    if not passages:
        return False
    text = squash(edited)
    return not any(all(f in text for f in passage) for passage in passages)


def finding_fixed(finding: str, checked: str, edited: str) -> bool:
    """Whether ``finding`` quotes ``checked`` and its quoted text is gone from
    ``edited``."""
    return gone_after_edit(quoted_passages(finding, checked), edited)


def claim_fixed(problem: str, checked: str, edited: str) -> bool:
    """Whether a claim-check line (``<the sentence, copied exactly> ||
    <wrong|unsupported>: …``) disputes a sentence of ``checked`` that is no
    longer in ``edited``."""
    sentence = problem.split("||", 1)[0].strip().removeprefix("-").strip(' "“”')
    fragments = _fragments(sentence)
    if not fragments or not all(f in squash(checked) for f in fragments):
        return False
    return gone_after_edit([fragments], edited)


_WRONG = re.compile(r"\|\|[\s*_`]*wrong(?![A-Za-z])", re.IGNORECASE)
# Words after a claim check's ``||`` (the copied sentence may hold one, as
# a norm or in code): the verdicts that keep a line, and the words that
# withdraw it.
_AFTER_BAR = re.compile(r"\|\|(.*)", re.DOTALL)
_WORD = re.compile(r"(?<![\w-])([A-Za-z]+)(?![\w-])")
_REPORTS = {"wrong", "unsupported"}
_WITHDRAWN = {"none", "fine", "ok", "correct", "supported", "withdrawn", "na"}


def reported_claims(lines: list[str]) -> list[str]:
    """The claim-check ``lines`` that report a problem. A line is dropped
    when a whole word right after one of its ``||`` withdraws it (``|| none``,
    ``|| fine``) and no "wrong" or "unsupported" follows its first ``||``;
    any other line is kept. A withdrawal word that opens a complaint
    ("|| correct: but the number is 7") is still dropped: the format puts the
    verdict first."""
    kept = []
    for line in lines:
        after = _AFTER_BAR.search(line)
        words = {w.lower() for w in _WORD.findall(after.group(1))} if after else set()
        openers = {
            m.group(1).lower()
            for part in line.split("||")[1:]
            if (m := _WORD.match(part.strip(" \t*_`")))
        }
        if words & _REPORTS or not openers & _WITHDRAWN:
            kept.append(line)
    if dropped := len(lines) - len(kept):
        logger.info("Dropped %d claim-check line(s) the checker withdrew.", dropped)
    return kept


def is_wrong(problem: str) -> bool:
    """Whether a claim-check line says its sentence is wrong (the paper
    contradicts it), not merely unsupported."""
    return bool(_WRONG.search(problem))


def fix_kept(
    before: list[str],
    after: list[str],
    old: dict[str, str],
    new: dict[str, str],
) -> bool:
    """Whether a corrected text (``new``, its parts) replaces ``old`` after a
    claim check found ``before`` in it and a recheck ``after`` in ``new``:
    no more of them wrong (rather than unsupported), and fewer problems, or
    as many with every sentence the first check disputed in ``old`` gone
    from ``new``. The recheck's count alone is noisy: a second reading
    finds another problem even in a fixed text. A reworded sentence still
    flagged also counts as gone; the notes then list the recheck's problems,
    which quote the new text."""

    def wrong(problems: list[str]) -> int:
        return sum(is_wrong(p) for p in problems)

    if wrong(after) > wrong(before):
        return False  # the fix made a claim the paper contradicts
    # What would be noted: the recheck's problems and the first ones it
    # missed that are still there word for word.
    if len(kept_problems(before, after, new)) < len(before):
        return True
    old_text, new_text = "\n".join(old.values()), "\n".join(new.values())
    return len(after) == len(before) and all(
        claim_fixed(problem, old_text, new_text) for problem in before
    )


def disputed(problem: str) -> list[str]:
    """The fragments of the sentence a claim-check line copies (before
    ``||``), split at its ellipses."""
    sentence = problem.split("||", 1)[0].strip().removeprefix("-").strip(' "“”')
    return _fragments(sentence)


def kept_problems(
    before: list[str], after: list[str], new: dict[str, str]
) -> list[str]:
    """What to note once a fix is kept: the recheck's problems (``after``)
    and every first-check problem (``before``) whose disputed sentence is
    still in ``new`` word for word and the recheck did not report again (a
    second reading misses some it saw the first time)."""
    text = squash("\n".join(new.values()))
    kept = list(after)
    for problem in before:
        fragments = disputed(problem)
        again = same_sentence_as_any(problem, after)
        if fragments and all(f in text for f in fragments) and not again:
            kept.append(problem)
    return kept


def _disputed_sentence(problem: str) -> str:
    return " ".join(disputed(problem)).rstrip(".!?。 ")


def same_sentence_as_any(problem: str, others: list[str]) -> bool:
    """Whether ``problem`` disputes the sentence one of ``others`` does (one
    copied sentence holds the other's words)."""
    sentence = _disputed_sentence(problem)
    return bool(sentence) and any(
        (other := _disputed_sentence(o)) and (sentence in other or other in sentence)
        for o in others
    )


# What a line carries before its prose: a list marker or a quote, then a bold
# lead-in label ("**결과.** "). A rewrite replaces only what follows it.
_LINE_PREFIX = re.compile(
    r"^(?:\s*(?:[-*+]|\d+[.)])\s+|\s*>\s*)*"
    r"(?:\*\*[^*\n]+\*\*(?:\((?:[^()\n]|\([^()\n]*\))*\))?\s*[:：—–-]?\s*)?"
)


def locate_disputed(text: str, problem: str) -> tuple[str, str] | None:
    """The sentence of ``text`` a claim-check line disputes, exactly as it
    stands there (inline markup kept, a line's list marker, quote mark and
    bold lead-in label left out), and the line it is in: the shortest run of
    sentences of one prose line whose words hold every fragment the line
    copies. None when no prose line holds them all (headings, table rows,
    code and display math are not rewritten), or the run would split
    emphasis, inline code or inline math (a price's ``$`` is prose, not a
    math mark); the sentence is then left as it is."""
    found = disputed_at(text, problem)
    if found is None:
        return None
    row, _, sentence = found
    return sentence, text.split("\n")[row]


def disputed_at(text: str, problem: str) -> tuple[int, int, str] | None:
    """Where :func:`locate_disputed`'s sentence is: ``(line index, offset in
    that line, the sentence)``."""
    fragments = disputed(problem)
    if not fragments:
        return None
    lines = text.split("\n")
    for row, (line, role) in enumerate(zip(lines, fence_roles(lines), strict=True)):
        stripped = line.strip()
        if (
            role != "prose"
            or stripped.startswith(("#", "|", "$$", "!["))
            or not all(f in squash(line) for f in fragments)
        ):
            continue
        prose = stripped[_LINE_PREFIX.match(stripped).end() :]  # type: ignore[union-attr]
        sentences = split_sentences(prose)
        for size in range(1, len(sentences) + 1):
            for first in range(len(sentences) - size + 1):
                span = " ".join(sentences[first : first + size])
                if all(f in squash(span) for f in fragments) and span in line:
                    start = line.index(span)
                    if _splits_markup(line, start, start + len(span)):
                        logger.info(
                            "Disputed sentence splits emphasis, code or math; "
                            "left as it is: %r",
                            span[:120],
                        )
                        return None
                    return row, start, span
        return None
    return None


def _splits_markup(line: str, start: int, end: int) -> bool:
    """Whether ``line[start:end]`` splits emphasis, inline code or inline
    math: such a span is not a sentence to replace on its own."""
    if any(line[start:end].count(mark) % 2 for mark in ("**", "`")):
        return True
    return any(a < start < b or a < end < b for a, b in inline_math_spans(line))
