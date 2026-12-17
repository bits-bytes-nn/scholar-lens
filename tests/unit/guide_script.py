"""A plain scripted guide run: the vehicle of the tests whose subject is
the shared post engine (checkpoints, coverage, the whole-post reads, the
earlier-section context, the length notes), not the guide itself.

The docs page (D1) gives a finding, a setting, a method and its figure
(E1-E4), the blog page (W1) a limitation (E5); the outline is
``tests.unit.test_guide_engine._outline`` and every draft passes its checks
on the first try. ``targets`` are the key targets the extraction finds
(none by default); the outline maps ``coverage`` from its
``mapped_from``-th answer on.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

from scholar_lens.application.evidence_writer import (
    ClaimCheck,
    Edit,
    EvidenceCheck,
    FixedSection,
    PostReview,
    SectionEdits,
    SectionReview,
)
from scholar_lens.application.guide_engine import (
    EvidenceGuide,
    EvidenceGuideEngine,
    GuideSettings,
)
from scholar_lens.application.ports import (
    AgentLimits,
    AgentOutcome,
    ModelRole,
    RoleSpec,
)
from scholar_lens.domain.coverage import ExtractedTarget, ExtractedTargets
from scholar_lens.domain.evidence import SourceDocument
from scholar_lens.domain.guide.evidence_guide import GuideOutline
from tests.fakes import claim_check, evidence_check, with_context
from tests.unit.test_guide_engine import _blog, _official, _outline

TOPIC = "Ray Serve batching"

# Two key targets of the docs: the first is the one a test may make the
# headline (the TL;DR then has to state it).
TARGETS = [
    ExtractedTarget(
        statement="Serve batches requests on each replica", kind="topic", source="D1"
    ),
    ExtractedTarget(
        statement="max_batch_size caps a batch, 10 by default",
        kind="topic",
        source="D1",
    ),
]

_DRAFTS = {
    "처리량을 묶어 올리는 배치": "Serve는 레플리카마다 요청을 묶어 처리량을 높입니다 [[E1]].",
    "컨트롤러와 프록시가 나누는 일": (
        "컨트롤러가 레플리카를 배치하고 프록시가 요청을 보냅니다 [[E3]].\n\n"
        "![Serve 구조](https://docs.ray.io/arch.png)\n\n"
        "| 구성요소 | 역할 |\n| --- | --- |\n| 컨트롤러 | 배치 |"
    ),
    "데코레이터 하나로 켜는 배치": "`max_batch_size` 기본값은 10입니다 [[E2]].",
    "지연과 맞바꾸는 처리량": "오래 기다리는 배치는 지연을 늘립니다 [[E5]].",
}
TLDR = "## TL;DR\n\nServe는 요청을 레플리카 단위로 모아 한 번에 처리합니다 [[E1]].\n"


class ScriptedGuide:
    def __init__(
        self,
        *,
        targets: list[ExtractedTarget] | None = None,
        mapped_from: int = 1,
        coverage: dict[str, list[str]] | None = None,
    ) -> None:
        self.targets = targets or []
        self.mapped_from = mapped_from
        self.coverage = coverage if coverage is not None else {}
        self.calls: list[str] = []
        self.follow_ups: list[str] = []
        self.read_prompts: list[str] = []
        self.outline_prompts: list[str] = []
        self.write_prompts: list[str] = []
        self.fix_prompts: list[str] = []

    async def run_agent(
        self, *, role, system, prompt, tools, limits: AgentLimits
    ) -> AgentOutcome:
        self.read_prompts.append(prompt)
        if "<already_recorded>" in prompt:  # the follow-up of a short read
            self.calls.append("follow-up")
            self.follow_ups.append(prompt)
            return AgentOutcome(text="", stop_reason="end_turn")
        self.calls.append("read")
        record = {t.__name__: t for t in tools}["record_evidence"]
        if "Page D1" in prompt:
            record(
                "finding",
                "레플리카마다 요청을 묶어 처리량을 높입니다",
                "Serve batches requests on each replica to raise throughput.",
                "S1",
            )
            record(
                "setting",
                "`max_batch_size` 기본값은 10입니다",
                "The default value of max_batch_size is 10.",
                "S2",
                "@serve.batch",
            )
            record(
                "method",
                "컨트롤러가 레플리카를 배치하고 프록시가 요청을 보냅니다",
                "The controller schedules replicas and the proxy routes each "
                "request to a replica.",
                "S3",
            )
            record("figure", "Serve 구조", "", "S3", "", "", "F1")
        else:
            record(
                "limitation",
                "오래 기다리는 배치는 지연을 늘립니다",
                "A batch that waits too long adds latency to every request in it.",
                "S1",
            )
        return AgentOutcome(text="done", stop_reason="end_turn")

    async def structured(self, *, role, system, prompt, schema, context=""):
        if schema is SectionEdits:  # a fix as one edit: the old section for the new
            old = prompt.split("<section>\n", 1)[1].split("\n</section>", 1)[0]
            new = await self.text(
                role=role, system=system, prompt=prompt, context=context
            )
            return SectionEdits(edits=[Edit(find=old.strip(), replace=new.strip())])
        if schema is FixedSection:  # a fix answers like a text call, structured
            section = await self.text(
                role=role, system=system, prompt=prompt, context=context
            )
            return FixedSection(section=section, notes="")
        prompt = with_context(context, prompt)
        self.calls.append(schema.__name__)
        if schema is ExtractedTargets:
            return ExtractedTargets(targets=list(self.targets))
        if schema is GuideOutline:
            self.outline_prompts.append(prompt)
            if len(self.outline_prompts) >= self.mapped_from:
                return _outline(coverage=self.coverage)
            return _outline()
        if schema is ClaimCheck:
            return claim_check(prompt)
        if schema is SectionReview:
            return SectionReview()
        if schema is EvidenceCheck:
            return evidence_check(prompt)
        if schema is PostReview:
            self.calls.append(
                "repetition" if "repetition only" in system else "consistency"
            )
            return PostReview()
        raise AssertionError(schema)

    async def text(self, *, role, system, prompt, context="") -> str:
        prompt = with_context(context, prompt)
        self.calls.append("text")
        if "<problems>" in prompt:
            self.fix_prompts.append(prompt)
            if "## TL;DR" in prompt:
                # The TL;DR fixed to state every target's evidence.
                return (
                    "## TL;DR\n\nServe는 레플리카마다 요청을 묶고, `max_batch_size` "
                    "기본값은 10입니다 [[E1, E2]].\n"
                )
            # Any other fix keeps the section as it is.
            return prompt.split("<section>\n", 1)[1].split("\n</section>", 1)[0]
        else:
            self.write_prompts.append(prompt)
        if "kind: tldr" in prompt:
            return TLDR
        title = prompt.split("title: ", 1)[1].split("\n", 1)[0]
        return f"## {title}\n\n{_DRAFTS.get(title, '내용입니다 [[E1]].')}\n"


def guide_engine(
    model: Any,
    store: Any = None,
    *,
    roles: Mapping[ModelRole, RoleSpec] | None = None,
    **settings: Any,
) -> EvidenceGuideEngine:
    """The guide engine on ``model`` (``store`` its reading cache and
    checkpoints), short drafts allowed (the scripted drafts are a sentence
    each)."""
    engine = EvidenceGuideEngine(
        model,
        GuideSettings(
            language=settings.pop("language", "Korean"),
            title_max_length=70,
            reader_tag="sonnet",
            min_total_chars=settings.pop("min_total_chars", 1_000),
            max_total_chars=settings.pop("max_total_chars", 2_000),
            **settings,
        ),
        store,
        checkpoints=store,
        roles=roles,
    )
    engine.limits = dataclasses.replace(
        engine.limits, min_length_share=0.0, short_draft_share=0.0
    )
    return engine


def run_guide(
    model: Any,
    engine: EvidenceGuideEngine | None = None,
    *,
    documents: Sequence[SourceDocument] | None = None,
    **settings: Any,
) -> tuple[EvidenceGuideEngine, EvidenceGuide]:
    """A run of ``engine`` (by default :func:`guide_engine` with
    ``settings``) on the docs page and the blog page (or ``documents``)."""
    engine = engine or guide_engine(model, **settings)
    pages = documents if documents is not None else [_official(), _blog()]
    return engine, asyncio.run(engine.write(TOPIC, pages))
