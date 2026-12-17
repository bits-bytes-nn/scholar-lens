"""The Strands adapter: usage per cycle, content-filtered text calls
repeated, and an answer cut at the output limit returned with its usage (no
Bedrock: Agent is replaced)."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import boto3
import pytest
from strands.types.exceptions import MaxTokensReachedException

from scholar_lens.adapters.bedrock import strands_models
from scholar_lens.adapters.bedrock.strands_models import RoleModel, StrandsLanguageModel


class FakeResult:
    def __init__(self, stop_reason: str, text: str) -> None:
        # "max_tokens": the agent raises, as Strands does.
        self.stop_reason = stop_reason
        self._text = text
        usage = {"inputTokens": 10, "outputTokens": 5}
        self.metrics = SimpleNamespace(
            agent_invocations=[SimpleNamespace(cycles=[SimpleNamespace(usage=usage)])],
            accumulated_usage=usage,
        )

    def __str__(self) -> str:
        return self._text


def _model(
    monkeypatch: pytest.MonkeyPatch, results: list[FakeResult]
) -> tuple[StrandsLanguageModel, list]:
    seen: list = []

    class FakeAgent:
        def __init__(self, *, model, **kwargs) -> None:
            assert kwargs["retry_strategy"] is not None
            seen.append(model)
            self.messages: list = []

        def add_middleware(self, *_) -> None:
            pass

        async def invoke_async(self, prompt, **_):
            result = results.pop(0)
            self.event_loop_metrics = result.metrics
            if result.stop_reason == "max_tokens":
                self.messages.append(
                    {"role": "assistant", "content": [{"text": str(result)}]}
                )
                raise MaxTokensReachedException("cut")
            return result

    monkeypatch.setattr(strands_models, "Agent", FakeAgent)
    monkeypatch.setattr(strands_models, "BedrockModel", lambda **kw: kw)
    events: list = []
    model = StrandsLanguageModel(
        None,  # type: ignore[arg-type]
        {
            "write": RoleModel(
                "arn:x", "global.anthropic.claude-opus-5-5", thinking=True
            )
        },
        events.append,
    )
    model._events = events  # type: ignore[attr-defined]
    return model, seen


def test_content_filtered_calls_are_repeated_last_without_thinking(monkeypatch) -> None:
    results = [FakeResult("content_filtered", "부분")] * 3 + [
        FakeResult("end_turn", "완성된 절입니다.")
    ]
    model, seen = _model(monkeypatch, list(results))
    assert (
        asyncio.run(model.text(role="write", system="s", prompt="p"))
        == "완성된 절입니다."
    )
    assert ["thinking" in m["additional_request_fields"] for m in seen] == [
        True,
        True,
        True,
        False,
    ]
    assert len(model._events) == 4  # type: ignore[attr-defined]


def test_a_plain_answer_is_not_repeated(monkeypatch) -> None:
    model, seen = _model(monkeypatch, [FakeResult("end_turn", "답입니다.")])
    assert asyncio.run(model.text(role="write", system="s", prompt="p")) == "답입니다."
    assert len(seen) == 1


def test_a_filtered_call_ends_on_the_fallback_model(monkeypatch) -> None:
    results = [FakeResult("content_filtered", "부분")] * 4 + [
        FakeResult("end_turn", "다른 모델의 절입니다.")
    ]
    seen: list = []

    class FakeAgent:
        def __init__(self, *, model, **_) -> None:
            seen.append(model["model_id"])

        def add_middleware(self, *_) -> None:
            pass

        async def invoke_async(self, prompt, **_):
            result = results.pop(0)
            self.event_loop_metrics = result.metrics
            return result

    monkeypatch.setattr(strands_models, "Agent", FakeAgent)
    monkeypatch.setattr(strands_models, "BedrockModel", lambda **kw: kw)
    events: list = []
    fallback = RoleModel("sonnet-arn", "global.anthropic.claude-sonnet-5-5")
    model = StrandsLanguageModel(
        None,  # type: ignore[arg-type]
        {
            "write": RoleModel(
                "opus-arn", "global.anthropic.claude-opus-5-5", fallback=fallback
            )
        },
        events.append,
    )
    assert (
        asyncio.run(model.text(role="write", system="s", prompt="p"))
        == "다른 모델의 절입니다."
    )
    assert seen == ["opus-arn"] * 4 + ["sonnet-arn"]
    assert events[-1].model_id == "global.anthropic.claude-sonnet-5-5"
    # Every invocation's wall time is on its last usage record.
    assert all(e.latency_ms is not None and e.latency_ms >= 0 for e in events)


def test_shared_context_goes_before_a_cache_point() -> None:
    from scholar_lens.adapters.bedrock.strands_models import _content

    assert _content("", "check these") == "check these"
    assert _content("evidence E1", "check these") == [
        {"text": "evidence E1"},
        {"cachePoint": {"type": "default"}},
        {"text": "check these"},
    ]


def test_an_answer_cut_at_the_output_limit_is_returned_with_its_usage(
    monkeypatch,
) -> None:
    model, _ = _model(monkeypatch, [FakeResult("max_tokens", "잘린 절")])
    text = asyncio.run(model.text(role="write", system="s", prompt="p"))
    assert text == "잘린 절"
    assert [e.output_tokens for e in model._events] == [5]  # type: ignore[attr-defined]


def test_an_agent_cut_at_the_output_limit_keeps_its_outcome(monkeypatch) -> None:
    from scholar_lens.application.ports import AgentLimits

    model, _ = _model(monkeypatch, [FakeResult("max_tokens", "")])
    outcome = asyncio.run(
        model.run_agent(
            role="write", system="s", prompt="p", tools=[], limits=AgentLimits(turns=3)
        )
    )
    assert outcome.stop_reason == "max_tokens"
    assert len(model._events) == 1  # type: ignore[attr-defined]


def test_an_evidence_run_stops_at_its_cost_ceiling() -> None:
    from scholar_lens.adapters.bedrock.role_models import budgeted
    from scholar_lens.adapters.bedrock.usage import TokenUsageTracker
    from scholar_lens.domain.usage import TokenBudgetExceeded, UsageEvent

    tracker = TokenUsageTracker()
    record = budgeted(tracker, 0.01)
    event = UsageEvent(
        stage="write",
        model_id="global.anthropic.claude-opus-5-5",
        input_tokens=1_000,
        output_tokens=100,
    )
    record(event)
    with pytest.raises(TokenBudgetExceeded):
        record(event.model_copy(update={"input_tokens": 100_000}))
    assert tracker.call_count == 2
    budgeted(tracker, None)(event)


@pytest.mark.parametrize(
    ("cost", "stops"),
    [(9.99, False), (10.0, False), (10.01, True)],
    ids=["below", "at", "above"],
)
def test_the_cost_ceiling_stops_a_run_only_once_passed(
    monkeypatch: pytest.MonkeyPatch, cost: float, stops: bool
) -> None:
    """The ceiling is spend allowed: a run at it goes on, the call that takes
    it past the ceiling stops it (the tracker: "the one that takes the
    estimated cost past it raises")."""
    from scholar_lens.adapters.bedrock import usage
    from scholar_lens.adapters.bedrock.role_models import budgeted
    from scholar_lens.domain.usage import TokenBudgetExceeded, UsageEvent

    # Each call costs its input tokens in cents.
    monkeypatch.setattr(usage, "event_cost_usd", lambda e: e.input_tokens / 100)
    tracker = usage.TokenUsageTracker()
    record = budgeted(tracker, 10.0)
    event = UsageEvent(stage="write", model_id="m", input_tokens=500, output_tokens=0)
    record(event)  # $5.00
    last = event.model_copy(update={"input_tokens": round((cost - 5) * 100)})
    if stops:
        with pytest.raises(TokenBudgetExceeded, match=r"\$10\.01 > \$10\.00"):
            record(last)
    else:
        record(last)
    assert round(tracker.cost_usd, 2) == cost and tracker.call_count == 2


def test_a_langchain_chain_stops_at_the_trackers_ceiling() -> None:
    """A chain outside the evidence engine (guide research, paper reading,
    survey finalization) reports through the tracker's callback: the call
    that crosses the ceiling raises out of the chain, and LangChain does
    not swallow it."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from scholar_lens.adapters.bedrock.usage import TokenUsageTracker
    from scholar_lens.domain.usage import TokenBudgetExceeded, UsageEvent

    class Priced(TokenUsageTracker):
        def on_llm_end(self, response, **kwargs):  # type: ignore[no-untyped-def]
            self.record(
                UsageEvent(
                    stage="research",
                    model_id="global.anthropic.claude-opus-5-5",
                    input_tokens=1_000_000,
                )
            )

    tracker = Priced()
    model = FakeListChatModel(responses=["a", "b"], callbacks=[tracker])
    model.invoke("hi")  # no ceiling yet
    tracker.limit_cost(1.0)
    with pytest.raises(TokenBudgetExceeded):
        model.invoke("hi")
    assert tracker.call_count == 2


def test_a_content_filtered_structured_call_moves_to_the_fallback_model(
    monkeypatch,
) -> None:
    from pydantic import BaseModel

    class Answer(BaseModel):
        section: str

    class Result:
        def __init__(self, stop: str, output: object) -> None:
            self.stop_reason = stop
            self.structured_output = output
            usage = {"inputTokens": 1, "outputTokens": 1}
            self.metrics = SimpleNamespace(
                agent_invocations=[
                    SimpleNamespace(cycles=[SimpleNamespace(usage=usage)])
                ],
                accumulated_usage=usage,
            )

    answers = [Result("content_filtered", None)] * 4 + [
        Result("end_turn", Answer(section="ok"))
    ]
    seen: list = []

    class FakeAgent:
        def __init__(self, *, model, **_) -> None:
            seen.append(model["model_id"])
            self.messages: list = []

        def add_middleware(self, *_) -> None:
            pass

        async def invoke_async(self, prompt, **_):
            result = answers.pop(0)
            self.event_loop_metrics = result.metrics
            return result

    monkeypatch.setattr(strands_models, "Agent", FakeAgent)
    monkeypatch.setattr(strands_models, "BedrockModel", lambda **kw: kw)
    fallback = RoleModel("sonnet-arn", "global.anthropic.claude-sonnet-5-5")
    model = StrandsLanguageModel(
        None,  # type: ignore[arg-type]
        {"write": RoleModel("opus-arn", "opus", fallback=fallback)},
        lambda _e: None,
    )
    out = asyncio.run(
        model.structured(role="write", system="s", prompt="p", schema=Answer)
    )
    assert out.section == "ok" and seen[-1] == "sonnet-arn"


class _StubBedrock:
    """Answers ConverseStream with no network and records each request: text,
    or the structured answer the request asks for (a native output schema, or
    the tool it offers)."""

    def __init__(self) -> None:
        self.requests: list[dict] = []

    def converse_stream(self, **request):
        self.requests.append(request)
        tools = request.get("toolConfig", {}).get("tools", [])
        names = [t["toolSpec"]["name"] for t in tools if "toolSpec" in t]
        answer = json.dumps({"section": "ok"})
        if "outputConfig" in request or not names:
            text = answer if "outputConfig" in request else "답입니다."
            blocks: list[dict] = [
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"text": text},
                    }
                },
                {"contentBlockStop": {"contentBlockIndex": 0}},
            ]
            stop = "end_turn"
        else:
            start = {"toolUse": {"toolUseId": "t1", "name": names[0]}}
            blocks = [
                {"contentBlockStart": {"contentBlockIndex": 0, "start": start}},
                {
                    "contentBlockDelta": {
                        "contentBlockIndex": 0,
                        "delta": {"toolUse": {"input": answer}},
                    }
                },
                {"contentBlockStop": {"contentBlockIndex": 0}},
            ]
            stop = "tool_use"
        usage = {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}
        return {
            "stream": [
                {"messageStart": {"role": "assistant"}},
                *blocks,
                {"messageStop": {"stopReason": stop}},
                {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}},
            ]
        }


def _stubbed(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[StrandsLanguageModel, _StubBedrock]:
    """The adapter on real Strands agents and BedrockModel, whose Bedrock
    client is replaced by a stub (static fake credentials: no AWS call)."""
    stub = _StubBedrock()
    real = strands_models.BedrockModel

    def model(**kwargs):
        built = real(**kwargs)
        built.client.converse_stream = stub.converse_stream
        return built

    monkeypatch.setattr(strands_models, "BedrockModel", model)
    session = boto3.Session(
        aws_access_key_id="stub",
        aws_secret_access_key="stub",
        region_name="us-east-1",
    )
    profile = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/x"
    adapter = StrandsLanguageModel(
        session, {"write": RoleModel(profile, "opus")}, lambda _e: None
    )
    return adapter, stub


def _message_cache_points(request: dict) -> int:
    return sum(
        "cachePoint" in block
        for message in request["messages"]
        for block in message["content"]
    )


def test_a_one_shot_text_call_writes_no_message_to_the_cache(monkeypatch) -> None:
    model, stub = _stubbed(monkeypatch)
    asyncio.run(model.text(role="write", system="s", prompt="p"))
    (request,) = stub.requests
    assert _message_cache_points(request) == 0
    assert "cachePoint" in request["system"][-1]


def test_a_text_call_with_context_caches_only_the_shared_prefix(monkeypatch) -> None:
    model, stub = _stubbed(monkeypatch)
    asyncio.run(model.text(role="write", system="s", prompt="p", context="evidence"))
    (request,) = stub.requests
    assert request["messages"][-1]["content"] == [
        {"text": "evidence"},
        {"cachePoint": {"type": "default"}},
        {"text": "p"},
    ]
    assert "cachePoint" in request["system"][-1]


@pytest.mark.parametrize("context, points", [("", 0), ("evidence", 1)])
def test_a_structured_call_caches_a_message_only_with_context(
    monkeypatch, context: str, points: int
) -> None:
    from pydantic import BaseModel

    class Answer(BaseModel):
        section: str

    model, stub = _stubbed(monkeypatch)
    out = asyncio.run(
        model.structured(
            role="write", system="s", prompt="p", schema=Answer, context=context
        )
    )
    assert out.section == "ok"
    assert stub.requests
    assert [_message_cache_points(r) for r in stub.requests] == [points] * len(
        stub.requests
    )
    assert all("cachePoint" in r["system"][-1] for r in stub.requests)


def test_an_agent_conversation_keeps_its_message_cache_point(monkeypatch) -> None:
    from scholar_lens.application.ports import AgentLimits

    model, stub = _stubbed(monkeypatch)
    asyncio.run(
        model.run_agent(
            role="write", system="s", prompt="p", tools=[], limits=AgentLimits(turns=3)
        )
    )
    assert [_message_cache_points(r) for r in stub.requests] == [1]


def test_each_context_part_ends_at_its_own_cache_point() -> None:
    from scholar_lens.adapters.bedrock.strands_models import _content

    point = {"cachePoint": {"type": "default"}}
    # Parts in order, most stable first, each before its cache point.
    assert _content(("earlier", "section"), "check") == [
        {"text": "earlier"},
        point,
        {"text": "section"},
        point,
        {"text": "check"},
    ]
    # A part of several blocks keeps them, before its one cache point: a
    # later call that appends a block reads this call's entry back.
    assert _content((("<e>\nE1", "\nE2"), "\n</e>\nown"), "check") == [
        {"text": "<e>\nE1"},
        {"text": "\nE2"},
        point,
        {"text": "\n</e>\nown"},
        point,
        {"text": "check"},
    ]
    # Empty parts and blocks are left out; no part, no cache point.
    assert _content(("", "section"), "check") == [
        {"text": "section"},
        point,
        {"text": "check"},
    ]
    assert _content((("", " "), " "), "check") == "check"
    # Parts past the last allowed join it, back to back as all parts are sent.
    assert _content(("a", "b", ("c", "d")), "check") == [
        {"text": "a"},
        point,
        {"text": "bcd"},
        point,
        {"text": "check"},
    ]
    # The context is the whole ask: no blank prompt block.
    assert _content("evidence", "") == [{"text": "evidence"}, point]


@pytest.mark.parametrize(
    "context, points", [(("", ""), 0), (("earlier", ""), 1), (("earlier", "own"), 2)]
)
def test_a_structured_call_caches_each_context_part(
    monkeypatch, context: tuple[str, ...], points: int
) -> None:
    from pydantic import BaseModel

    class Answer(BaseModel):
        section: str

    model, stub = _stubbed(monkeypatch)
    asyncio.run(
        model.structured(
            role="write", system="s", prompt="p", schema=Answer, context=context
        )
    )
    assert stub.requests
    assert [_message_cache_points(r) for r in stub.requests] == [points] * len(
        stub.requests
    )
    first = stub.requests[0]["messages"][0]["content"]
    assert first[-1] == {"text": "p"}
    # The request stays within Bedrock's four cache points.
    assert all(
        _message_cache_points(r)
        + sum("cachePoint" in b for b in r["system"])
        + sum("cachePoint" in t for t in r.get("toolConfig", {}).get("tools", []))
        <= 4
        for r in stub.requests
    )


def test_an_invocations_latency_goes_on_its_last_cycle_only() -> None:
    events: list = []
    model = StrandsLanguageModel(
        None,  # type: ignore[arg-type]
        {"write": RoleModel("arn", "global.anthropic.claude-opus-5-5")},
        events.append,
    )
    usage = {"inputTokens": 10, "outputTokens": 5}
    metrics = SimpleNamespace(
        agent_invocations=[SimpleNamespace(cycles=[SimpleNamespace(usage=usage)] * 3)],
        accumulated_usage=usage,
    )
    model._usage("write", metrics, latency_ms=1234)  # type: ignore[arg-type]
    assert [e.latency_ms for e in events] == [None, None, 1234]


def test_an_answer_the_filter_stopped_on_every_try_comes_back_cut(monkeypatch) -> None:
    """A content-filtered last try is incomplete whatever its last line looks
    like (here a list item, which reads as finished)."""
    partial = "## 공격\n\n- 직접 주입은 시스템 프롬프트를 덮어씁니다.\n- 간접 주입"
    model, _ = _model(monkeypatch, [FakeResult("content_filtered", partial)] * 4)
    text = asyncio.run(model.text(role="write", system="s", prompt="p"))
    assert text == partial and text.cut  # type: ignore[attr-defined]


@pytest.mark.parametrize("stop", ["end_turn", "stop_sequence"])
def test_a_finished_answer_is_not_cut(monkeypatch, stop: str) -> None:
    model, _ = _model(monkeypatch, [FakeResult(stop, "답입니다.")])
    text = asyncio.run(model.text(role="write", system="s", prompt="p"))
    assert not text.cut  # type: ignore[attr-defined]


def test_the_cost_ceiling_records_the_whole_invocation_before_stopping() -> None:
    """An invocation is billed whole: every cycle is recorded, then the passed
    ceiling stops the run."""
    from scholar_lens.adapters.bedrock.role_models import budgeted
    from scholar_lens.adapters.bedrock.usage import TokenUsageTracker
    from scholar_lens.domain.usage import TokenBudgetExceeded

    tracker = TokenUsageTracker()
    model = StrandsLanguageModel(
        None,  # type: ignore[arg-type]
        {"write": RoleModel("arn", "global.anthropic.claude-opus-5-5")},
        budgeted(tracker, 0.50),
    )
    usage = {"inputTokens": 100_000, "outputTokens": 10_000}
    metrics = SimpleNamespace(
        agent_invocations=[SimpleNamespace(cycles=[SimpleNamespace(usage=usage)] * 10)],
        accumulated_usage=usage,
    )
    with pytest.raises(TokenBudgetExceeded):
        model._usage("write", metrics, latency_ms=99)  # type: ignore[arg-type]
    assert tracker.call_count == 10


def test_a_failing_usage_listener_never_fails_the_call() -> None:
    """The tracker's LangChain callbacks raise (``raise_error``) for the
    ceiling only: a progress report that breaks is logged."""
    from scholar_lens.adapters.bedrock.usage import TokenUsageTracker
    from scholar_lens.domain.usage import UsageEvent

    def broken(_tracker: object, _event: object) -> None:
        raise RuntimeError("progress store down")

    tracker = TokenUsageTracker(listener=broken)
    tracker.record(UsageEvent(stage="write", model_id="m", input_tokens=1))
    assert tracker.call_count == 1


async def test_an_async_langchain_call_stops_at_the_trackers_ceiling() -> None:
    """``ainvoke`` (what the guide research chains use) raises the ceiling
    through LangChain's async callback manager too."""
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from scholar_lens.adapters.bedrock.usage import TokenUsageTracker
    from scholar_lens.domain.usage import TokenBudgetExceeded, UsageEvent

    class Priced(TokenUsageTracker):
        def on_llm_end(self, response, **kwargs):  # type: ignore[no-untyped-def]
            self.record(
                UsageEvent(
                    stage="research",
                    model_id="global.anthropic.claude-opus-5-5",
                    input_tokens=1_000_000,
                )
            )

    tracker = Priced()
    model = FakeListChatModel(responses=["a", "b"], callbacks=[tracker])
    await model.ainvoke("hi")  # no ceiling yet
    tracker.limit_cost(1.0)
    with pytest.raises(TokenBudgetExceeded):
        await model.ainvoke("hi")
    assert tracker.call_count == 2


def test_a_gpt_role_sends_reasoning_effort_and_no_cache_config() -> None:
    from scholar_lens.adapters.bedrock.strands_models import (
        RoleModel,
        StrandsLanguageModel,
        request_fields,
    )

    gpt = RoleModel(
        invoke_id="global.openai.gpt-6.2-sol",
        model_label="global.openai.gpt-6.2-sol",
        effort="high",
        thinking=True,
    )
    claude = RoleModel(
        invoke_id="global.anthropic.claude-opus-5-5",
        model_label="global.anthropic.claude-opus-5-5",
        effort="high",
        thinking=True,
    )
    assert request_fields(gpt) == {"reasoning": {"effort": "high"}}
    assert request_fields(claude) == {
        "output_config": {"effort": "high"},
        "thinking": {"type": "adaptive"},
    }
    model = StrandsLanguageModel(
        boto3.Session(region_name="us-west-2"), {"write": gpt}, lambda _: None
    )._model("write")
    assert model.config.get("cache_config") is None


def test_a_gpt_role_behind_a_profile_arn_drops_its_replayed_reasoning() -> None:
    # The ARN names no vendor; Strands' replay rule must see the GPT model.
    from scholar_lens.adapters.bedrock.strands_models import (
        RoleModel,
        StrandsLanguageModel,
    )

    arn = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc"
    spec = RoleModel(
        invoke_id=arn,
        model_label="global.openai.gpt-6.2-sol",
        effort="low",
        thinking=True,
    )
    model = StrandsLanguageModel(
        boto3.Session(region_name="us-west-2"), {"read": spec}, lambda _: None
    )._model("read")
    turn = [
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "thinking"}}},
                {"toolUse": {"toolUseId": "t1", "name": "f", "input": {}}},
            ],
        }
    ]
    kinds = [
        list(b) for m in model._format_bedrock_messages(turn) for b in m["content"]
    ]
    assert kinds == [["toolUse"]]
    assert model.config["model_id"] == arn  # the call still goes to the ARN
