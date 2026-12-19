"""What deleting unsupported sentences leaves behind (docs/design.md, 4.5).

The claim check deletes the sentences it still objects to after the
writer's narrowing (:func:`~.evidence_draft.drop_sentences`), and the
sentences around them were written with them. The checks here read the
draft before a deletion and the sentences it removed, and name what the
deletion orphaned (the engine has the writer mend it once), from
the draft's structure only: lines, sentences, headings and evidence
markers. A sentence that cites evidence stands on it; one that cites none
(a set-up, a connective, a marked illustration) takes its sense from its
neighbours, so it is what a deletion strands:

- ``continues``: an uncited sentence right after a removed one in its
  paragraph (an illustration whose premise went, a "so" whose cause went);
- ``setup``: a marked illustration (``[[EX]]``) whose paragraph's rest was
  removed (an example set up and never worked through);
- ``lead_in``: a line that announces what follows (it ends with a colon or
  "다음과 같습니다") whose following block was removed whole;
- ``heading``: a subsection heading naming what only removed sentences
  said (two or more of its word stems are in a removed sentence of the
  subsection and nowhere else in it).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from scholar_lens.domain.evidence_draft import (
    block_lines,
    cited_ids,
    is_illustration,
    prose_sentences,
)
from scholar_lens.domain.quoted_notes import normalized, unmarked
from scholar_lens.domain.text import clip

ORPHAN_KINDS = ("continues", "setup", "lead_in", "heading")

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
# The end of a line that announces the block after it.
_LEAD_IN_END = re.compile(
    r"(?:[:：]|(?:다음과|아래와)\s*같습니다\.?|as follows[.:]?)$", re.IGNORECASE
)
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*|[가-힣]+")
# The heading stems only removed sentences hold for a heading orphan.
_HEADING_STEMS = 2


@dataclass(frozen=True)
class Orphan:
    """A passage a deletion left depending on what was removed.

    Attributes:
        kind: One of :data:`ORPHAN_KINDS`.
        text: The kept sentence, line or heading text (as the draft has it).
        removed: The removed sentence it depended on.
    """

    kind: str
    text: str
    removed: str

    @property
    def message(self) -> str:
        """The problem as the writer is shown it."""
        gone = clip(self.removed, 160)
        what = {
            "continues": "the sentence before it was removed as unsupported, so it "
            "may lean on what is gone",
            "setup": "what it sets up was removed as unsupported, so it leads "
            "nowhere",
            "lead_in": "the block it announces was removed as unsupported",
            "heading": "the heading names what a removed sentence said",
        }[self.kind]
        act = (
            "retitle the subsection after what it still says"
            if self.kind == "heading"
            else "make it stand without the removed text or delete it"
        )
        return (
            f"{what} (removed: {gone}); {act}, adding no claim the evidence "
            f"does not support: {clip(self.text, 200)}"
        )


def _uncited(sentence: str) -> bool:
    return not cited_ids(sentence)


def _stems(text: str) -> set[str]:
    """The word stems of ``text``: a Hangul word's first two syllables, a
    Latin word's first six letters (lower-cased); shorter words left out."""
    out = set()
    for word in _WORD.findall(unmarked(text)):
        if word[0].isascii():
            if len(word) >= 3:
                out.add(word.lower()[:6])
        elif len(word) >= 2:
            out.add(word[:2])
    return out


def deletion_orphans(before: str, removed: Sequence[str]) -> list[Orphan]:
    """The passages of ``before`` that removing ``removed`` (claim units as
    :func:`~.evidence_draft.drop_sentences` takes them, each removed once
    from the first line that holds it) leaves depending on removed text,
    in reading order (see the module docstring).

    Args:
        before: The draft before the deletion.
        removed: The sentences (and table rows) the deletion removed.

    Returns:
        The orphans, each kept passage once.
    """
    if not removed:
        return []
    lines = before.split("\n")
    roles = block_lines(before)
    pending = Counter(removed)
    # Per line: its sentences and whether each was removed; whether the
    # line went whole; its heading level (0 for other lines).
    sentences: list[list[tuple[str, bool]]] = []
    gone: list[bool] = []
    level: list[int] = []
    for line, role in zip(lines, roles, strict=True):
        heading = _HEADING.match(line) if role == "prose" else None
        level.append(len(heading.group(1)) if heading else 0)
        if role != "prose" or heading or not line.strip():
            sentences.append([])
            gone.append(False)
            continue
        if _TABLE_ROW.match(line):
            row = line.strip()
            took = pending[row] > 0
            if took:
                pending[row] -= 1
            sentences.append([])
            gone.append(took)
            continue
        flags = []
        for s in prose_sentences(line):
            took = pending[s] > 0
            if took:
                pending[s] -= 1
            flags.append((s, took))
        sentences.append(flags)
        gone.append(bool(flags) and all(t for _, t in flags))
    found: list[Orphan] = []
    for i, flags in enumerate(sentences):
        for j, (s, took) in enumerate(flags):
            if took or not _uncited(s):
                continue
            if j > 0 and flags[j - 1][1]:
                found.append(Orphan("continues", s, flags[j - 1][0]))
            elif (
                j + 1 < len(flags)
                and all(t for _, t in flags[j + 1 :])
                and is_illustration(s)
            ):
                found.append(Orphan("setup", s, flags[j + 1][0]))
        if flags and not flags[-1][1] and _LEAD_IN_END.search(_end(flags[-1][0])):
            block = _next_block(lines, level, i)
            if block and all(gone[k] for k in block):
                first = next((s for s, _ in sentences[block[0]]), lines[block[0]])
                found.append(Orphan("lead_in", flags[-1][0], first.strip()))
    found += _heading_orphans(lines, level, sentences, gone)
    seen: set[str] = set()
    out = []
    for o in found:
        if o.text not in seen:
            seen.add(o.text)
            out.append(o)
    return out


def _end(sentence: str) -> str:
    """The sentence as its end is read: markers out, trailing space cut."""
    return unmarked(sentence).rstrip()


def _next_block(lines: Sequence[str], level: Sequence[int], i: int) -> list[int]:
    """The lines of the block after line ``i`` (past blank lines): a list,
    table or paragraph up to the next blank line or heading; none at a
    heading or the end."""
    k = i + 1
    while k < len(lines) and not lines[k].strip():
        k += 1
    block = []
    while k < len(lines) and lines[k].strip() and not level[k]:
        block.append(k)
        k += 1
    return block


def _heading_orphans(
    lines: Sequence[str],
    level: Sequence[int],
    sentences: Sequence[Sequence[tuple[str, bool]]],
    gone: Sequence[bool],
) -> list[Orphan]:
    """Subsection headings (``###`` and deeper) two or more of whose stems
    only the subsection's removed sentences hold."""
    out = []
    starts = [i for i, lv in enumerate(level) if lv]
    for n, i in enumerate(starts):
        if level[i] < 3:
            continue
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        removed = [s for k in range(i + 1, end) for s, took in sentences[k] if took]
        if not removed:
            continue
        kept: list[str] = []
        for k in range(i + 1, end):
            if sentences[k]:
                kept += [s for s, took in sentences[k] if not took]
            elif not gone[k]:
                kept.append(lines[k])
        kept_text = " ".join(kept)
        title = _HEADING.match(lines[i]).group(2)  # type: ignore[union-attr]
        only_removed = _stems(title) - _stems(kept_text)
        best = max(removed, key=lambda s: len(only_removed & _stems(s)))
        if len(only_removed & _stems(best)) >= _HEADING_STEMS:
            out.append(Orphan("heading", title, best))
    return out


def present(passage: str, markdown: str) -> bool:
    """Whether ``markdown`` still has ``passage`` (markers and whitespace
    aside)."""
    return normalized(passage) in normalized(markdown)
