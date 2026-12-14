"""Test doubles shared across the suite that need no adapter (the unit
tests import only these; adapter-backed doubles are in
``tests/integration/fakes.py``)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from scholar_lens.application.evidence_writer import (
    ClaimCheck,
    EvidenceCheck,
    EvidenceVerdict,
    SentenceVerdict,
)
from scholar_lens.application.ports import ModelContext
from scholar_lens.domain.evidence_draft import section_problems
from scholar_lens.domain.verifiers import VerifierSet


def no_checks() -> VerifierSet:
    """A verifier set that finds nothing."""
    return VerifierSet(())


def draft_problems(markdown: str, **checks: Any) -> list[str]:
    """The messages of ``section_problems`` (same arguments)."""
    return [p.text for p in section_problems(markdown, **checks)]


def with_context(context: ModelContext, prompt: str) -> str:
    """A scripted model's view of a call: the text the model reads, its
    context parts (one string, or the parts a cached call passes, each one
    text or several blocks) and its prompt back to back, as they are sent."""
    parts = (context,) if isinstance(context, str) else context
    return "".join(
        [*("".join((p,) if isinstance(p, str) else p) for p in parts), prompt]
    )


_ITEM = re.compile(r"^(\d+)\. (.*)$", re.M)

Judge = Callable[[int, str], "tuple[str, str] | None"]


def claim_check(prompt: str, judge: Judge | None = None) -> ClaimCheck:
    """A claim check that answers every numbered item of ``prompt``, as the
    contract asks: ``judge(n, sentence)`` gives an item's (verdict, reason),
    None (and no judge) for supported."""
    verdicts = []
    for number, sentence in _ITEM.findall(prompt):
        found = judge(int(number), sentence) if judge else None
        verdict, reason = found or ("supported", "")
        verdicts.append(
            SentenceVerdict(n=int(number), verdict=verdict, reason=reason)  # type: ignore[arg-type]
        )
    return ClaimCheck(verdicts=verdicts)


_EVIDENCE_ITEM = re.compile(r"^\[([^\]]+)\] \(", re.M)


def evidence_check(
    prompt: str, wrong: Callable[[str], str | None] | None = None
) -> EvidenceCheck:
    """An evidence check that answers every item of ``prompt``, as the
    contract asks: ``wrong(id)`` gives a wrong item's reason, None (and no
    ``wrong``) for consistent."""
    verdicts = []
    for eid in _EVIDENCE_ITEM.findall(prompt):
        reason = wrong(eid) if wrong else None
        verdicts.append(
            EvidenceVerdict(id=eid, verdict="wrong", reason=reason)
            if reason is not None
            else EvidenceVerdict(id=eid, verdict="consistent")
        )
    return EvidenceCheck(verdicts=verdicts)
