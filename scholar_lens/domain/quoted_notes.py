"""PR notes that name passages of the post (docs/design.md, 4.5).

A note made while a section is written ("check these sentences", "the
section still has this slip") names a passage of the post as it stood then.
A later fix may rewrite or delete the passage, and the note would stay on
the checklist for a problem the post no longer has. Only notes whose items
code checks again quote (a review problem or an orphan, found once, does
not: a reworded sentence may keep it). Such a note carries its items with
the passage each quotes (:class:`QuotedNote`), and the run's final notes
keep only the items whose passage the final post still has
(:func:`settle_notes`): a note with none left goes, the others are shown
with the items left. An item that quotes nothing, or a passage the post
did not have when the note was made (a reviewer's paraphrase), always
stays. An item also carries the problems it reports (their kind and item,
:attr:`QuotedItem.problems`): what a later check of the whole post skips
when a note already reports it (:func:`settled_items`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from scholar_lens.domain.text import clip

# Evidence and illustration markers ("[[E12]]", "[[E1], [E2]]", "[[EX]]")
# and a survey's citation keys ("[@key]"): what code adds to or removes from
# the text between a note and the final post.
_MARKS = re.compile(r"\[\[[^\]]*\]\]|\[\[[^\]]*\](?:\s*,\s*\[[^\]]*\])+\]|\[@[^\]]+\]")
_SPACE = re.compile(r"\s+")
# The mark a clipped quote ends with (domain/text.py::clip).
_CLIP_MARK = "…"
# The count a note's head may show, replaced by the items it shows.
COUNT = "{n}"


def unmarked(text: str) -> str:
    """``text`` without its markers and citation keys (a space for each)."""
    return _MARKS.sub(" ", text)


def normalized(text: str) -> str:
    """``text`` as passages are compared: markers, citation keys, a clip
    mark and every space out (a marker's removal leaves a space before the
    period; a note folds whitespace)."""
    return _SPACE.sub("", _MARKS.sub("", text)).replace(_CLIP_MARK, "")


class QuotedItem(BaseModel):
    """One item of a note: as shown, the passage it quotes ("" when it
    quotes none) and the (kind, item) of each problem it reports (a
    :class:`~scholar_lens.domain.verifiers.Problem`'s ``kind`` and ``item``;
    none for a note that reports no checked problem)."""

    model_config = ConfigDict(extra="forbid")

    text: str
    quote: str = ""
    problems: list[tuple[str, str]] = Field(default_factory=list)


class QuotedNote(BaseModel):
    """A note made of items that quote the post: ``head`` (its count shown
    in place of :data:`COUNT`), then up to ``shown`` items joined by " | "."""

    model_config = ConfigDict(extra="forbid")

    head: str
    items: list[QuotedItem]
    shown: int = 5

    def render(self, items: Sequence[QuotedItem] | None = None) -> str:
        """The note with ``items`` (default: all of its items)."""
        chosen = self.items if items is None else list(items)
        return self.head.replace(COUNT, str(len(chosen))) + " | ".join(
            i.text for i in chosen[: self.shown]
        )


def quoted_note(
    head: str,
    items: Iterable[tuple[str, str]],
    draft: str,
    *,
    shown: int = 5,
    problems: Sequence[Sequence[tuple[str, str]]] = (),
) -> QuotedNote:
    """A note of ``items`` ((as shown, passage quoted)) made on ``draft``: a
    passage ``draft`` does not have is not kept as the item's quote (the
    item then always stays).

    Args:
        head: The note's head (:data:`COUNT` for its item count).
        items: (text shown, passage it quotes) per item.
        draft: The text the passages are quoted from.
        shown: How many items the note shows.
        problems: The (kind, item) of the problems each item reports, by
            the items' order (an item past its end reports none).

    Returns:
        The note.
    """
    text = normalized(draft)
    return QuotedNote(
        head=head,
        items=[
            QuotedItem(
                text=shown_text,
                quote=quote if quote.strip() and normalized(quote) in text else "",
                problems=list(problems[i]) if i < len(problems) else [],
            )
            for i, (shown_text, quote) in enumerate(items)
        ],
        shown=shown,
    )


def settle_notes(
    notes: Sequence[str], quoted: Mapping[str, QuotedNote], post: str
) -> list[str]:
    """``notes`` as the final ``post`` leaves them: a note of ``quoted`` (by
    its full rendering) keeps the items whose passage ``post`` still has
    (and those that quote none) and goes when none is left; other notes
    stay as they are.

    Args:
        notes: The run's notes, in order.
        quoted: Rendered note -> its items.
        post: The final post (markers may still be in it).

    Returns:
        The notes left, in order.
    """
    out = []
    for note, q, left in _settled(notes, quoted, post):
        if q is None:
            out.append(note)
        elif left:
            out.append(q.render(left))
    return out


def settled_items(
    notes: Sequence[str],
    quoted: Mapping[str, QuotedNote],
    post: str,
    *,
    max_chars: int | None = None,
) -> list[QuotedItem]:
    """The items of ``quoted``'s notes among ``notes`` that :func:`settle_notes`
    leaves for the final ``post`` and shows, in order: what the notes still
    report to a reader. An item past a note's ``shown`` is not shown; with
    ``max_chars``, neither is one cut off when the note is clipped to it.

    Args:
        notes: The run's notes, in order.
        quoted: Rendered note -> its items.
        post: The final post (markers may still be in it).
        max_chars: The length a reader sees of each note (None: all of it).

    Returns:
        The items shown, in order.
    """
    out = []
    for _, q, left in _settled(notes, quoted, post):
        if q is None:
            continue
        seen = q.render(left)
        if max_chars is not None:
            seen = clip(seen, max_chars).removesuffix("…").rstrip()
        seen = " ".join(seen.split())
        shown = q.head.replace(COUNT, str(len(left)))
        for n, item in enumerate(left[: q.shown]):
            shown += (" | " if n else "") + item.text
            if not seen.startswith(" ".join(shown.split())):
                break
            out.append(item)
    return out


def _settled(
    notes: Sequence[str], quoted: Mapping[str, QuotedNote], post: str
) -> list[tuple[str, QuotedNote | None, list[QuotedItem]]]:
    """Each note, its items (None: it quotes nothing) and the items left."""
    text = normalized(post)
    out: list[tuple[str, QuotedNote | None, list[QuotedItem]]] = []
    for note in notes:
        q = quoted.get(note)
        left = (
            [i for i in q.items if not i.quote or normalized(i.quote) in text]
            if q
            else []
        )
        out.append((note, q, left))
    return out
