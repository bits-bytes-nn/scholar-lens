"""The use cases set the run's cost ceiling on the tracker before their first
paid call, so the LangChain calls around the evidence engine (survey
finalization) count against it; the sections engine checks its own."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from scholar_lens.application.use_cases import paper as paper_use_case
from scholar_lens.application.use_cases import survey_write as survey_use_case
from scholar_lens.configs.config import Config
from scholar_lens.domain.jobs import JobRequest


class Stop(Exception):
    """Raised by the first paid step: the test only looks at what came first."""


def _context() -> Any:
    context = MagicMock()
    context.config = Config()
    context.require_conventions.return_value.type_problem.return_value = ""
    context.require_conventions.return_value.language_problem.return_value = ""
    return context


async def _no_guideline(_context: Any) -> None:
    return None


@pytest.mark.parametrize("kind", ["review", "summarize"])
async def test_a_paper_run_leaves_the_ceiling_to_the_sections_engine(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The sections engine checks its own ceiling before each of its calls:
    the use case sets none on the tracker before reading."""
    monkeypatch.setattr(paper_use_case, "load_translation_guideline", _no_guideline)
    tracker = MagicMock()
    tools = MagicMock()
    seen: dict[str, Any] = {}

    async def read(*_: Any, **__: Any) -> Any:
        seen["limit"] = tracker.limit_cost.call_args
        raise Stop

    tools.read = read
    request = JobRequest(kind=kind, source="2106.09685")  # type: ignore[arg-type]
    with pytest.raises(Stop):
        await paper_use_case.run_paper(_context(), request, tracker, tools)
    assert seen["limit"] is None


async def test_a_survey_write_limits_the_tracker_before_its_finalization_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(survey_use_case, "load_translation_guideline", _no_guideline)
    monkeypatch.setattr(survey_use_case, "read_plan_text", lambda *_: "{}")
    monkeypatch.setattr(survey_use_case, "load_plan", lambda *_: (MagicMock(), []))
    tracker = MagicMock()
    tools = MagicMock()
    tools.writing.max_cost_usd = 60.0
    seen: dict[str, Any] = {}

    def finalizer(_tracker: Any) -> Any:
        seen["limit"] = tracker.limit_cost.call_args
        raise Stop

    tools.finalizer = finalizer
    request = JobRequest(kind="survey_write", plan="plan.json")
    with pytest.raises(Stop):
        await survey_use_case.run_survey_write(_context(), request, tracker, tools)
    assert seen["limit"] == ((60.0,),)
