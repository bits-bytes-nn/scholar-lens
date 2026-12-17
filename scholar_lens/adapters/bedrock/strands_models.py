"""The engine's LanguageModel port on Strands Agents and Amazon Bedrock.

Each role (read, outline, write, evaluate) has its model, effort and output
limit. Every model call is recorded as a :class:`UsageEvent` under the current
stage (one per agent cycle), also when the call fails. Retries are bounded:
botocore sends a request at most twice (a dropped connection, a throttled
start), and Strands retries a throttle up to three attempts with backoff,
also one that arrives inside the response stream, which botocore never sees:
at most six requests per attempt. A content-filtered answer adds attempts (the same
model twice more, once without thinking, then the role's fallback model). Strands also retries a structured
answer that fails its schema. An answer cut at the
output limit is returned as such (``stop_reason="max_tokens"``), not raised:
an agent's tool calls up to then stand.

Cache policy: the system prompt and tool definitions are cached (every call
of a role repeats them). A message is cached only where a call names a shared
prefix: a ``context`` (a cache point after each part, placed here; Strands
leaves them as placed) or an agent's conversation, which is re-sent every
cycle (Strands places that point). A one-shot call without ``context``
writes no message cache entry, which nothing would read back at the
cache-write price.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.config import Config
from strands import Agent, ModelRetryStrategy, tool
from strands.models import BedrockModel
from strands.models.model import CacheConfig
from strands.telemetry.metrics import EventLoopMetrics
from strands.types.exceptions import MaxTokensReachedException

from scholar_lens.adapters.retry import boto_retries
from scholar_lens.application.ports import (
    MAX_CONTEXT_PARTS,
    AgentLimits,
    AgentOutcome,
    ContextPart,
    ModelContext,
    ModelRole,
    ModelText,
    SchemaT,
)
from scholar_lens.domain.model_registry import model_info_for_invoked_id
from scholar_lens.domain.usage import TokenBudgetExceeded, UsageEvent
from scholar_lens.domain.usage_context import current_stage

logger = logging.getLogger(__name__)

_ATTEMPTS = 3
_CLIENT_CONFIG = Config(
    retries=boto_retries(2),
    read_timeout=600,
    connect_timeout=20,
)
_STRUCTURED_ATTEMPTS = 3
# Repeats of a text call Bedrock's content filter stopped.
_FILTERED_RETRIES = 2
# The stop reasons of a text answer the model finished; any other (the
# output limit, the content filter, a guardrail) leaves it cut.
_FINISHED = frozenset({"end_turn", "stop_sequence"})


@dataclass(frozen=True)
class RoleModel:
    """How a role calls Bedrock: ``invoke_id`` is what is called (an
    inference profile id, or the kind's application profile ARN);
    ``model_label`` names the model in usage records."""

    invoke_id: str
    model_label: str
    effort: str = "medium"
    thinking: bool = False
    max_tokens: int = 32_000
    # Another model for a text call Bedrock's content filter keeps stopping.
    fallback: RoleModel | None = None


def _blocks(part: ContextPart) -> list[str]:
    """The part's content blocks (a text part is one), blank ones left out."""
    blocks = (part,) if isinstance(part, str) else part
    return [b for b in blocks if b.strip()]


def _context_parts(context: ModelContext) -> list[list[str]]:
    """The non-empty parts of ``context`` as their content blocks, at most
    :data:`MAX_CONTEXT_PARTS`: parts past the last allowed one join it as
    one text, back to back as every part is sent (the earlier, more stable
    parts keep their own cache points)."""
    given = (context,) if isinstance(context, str) else context
    parts = [blocks for p in given if (blocks := _blocks(p))]
    if len(parts) > MAX_CONTEXT_PARTS:
        last = MAX_CONTEXT_PARTS - 1
        parts = [
            *parts[:last],
            ["".join("".join(blocks) for blocks in parts[last:])],
        ]
    return parts


def _content(context: ModelContext, prompt: str) -> str | list[dict[str, object]]:
    """The user turn: each part of ``context`` (what repeated calls share:
    evidence, source passages; the most stable first) followed by a cache
    point, then ``prompt``. Calls that share a part and everything before
    it read that prefix at the cache-read rate. A blank ``prompt`` (the
    context is the whole ask) is left out: Bedrock rejects a blank block."""
    parts = _context_parts(context)
    if not parts:
        return prompt
    content: list[dict[str, object]] = []
    for blocks in parts:
        content += [{"text": b} for b in blocks]
        content.append({"cachePoint": {"type": "default"}})
    return [*content, {"text": prompt}] if prompt.strip() else content


def _judged_as(model: Any, model_label: str) -> Any:
    """``model`` (a ``BedrockModel`` invoked through an application
    inference profile ARN, which names no vendor) with Strands' per-vendor
    rule for replaying reasoning blocks decided by the system profile the
    ARN copies: GPT rejects its own ``reasoningText`` in the history."""
    rejects = getattr(model, "_rejects_reasoning_block", None)
    if rejects is None:
        return model

    def by_label(reasoning: Any) -> bool:
        invoked = model.config["model_id"]
        model.config["model_id"] = model_label
        try:
            return bool(rejects(reasoning))
        finally:
            model.config["model_id"] = invoked

    model._rejects_reasoning_block = by_label
    return model


def _openai(spec: RoleModel) -> bool:
    """Whether the role's model takes the GPT request shape (no explicit
    cache points: Bedrock caches its prompt prefixes implicitly)."""
    info = model_info_for_invoked_id(spec.model_label)
    return info is not None and info.reasoning_effort_field


def request_fields(spec: RoleModel, *, thinking: bool | None = None) -> dict[str, Any]:
    """The model-specific request fields of a role: GPT takes its effort as
    ``reasoning.effort`` (it always reasons); Claude its effort as
    ``output_config.effort`` and, when asked, adaptive thinking."""
    if _openai(spec):
        return {"reasoning": {"effort": spec.effort}}
    fields: dict[str, Any] = {"output_config": {"effort": spec.effort}}
    if spec.thinking if thinking is None else thinking:
        fields["thinking"] = {"type": "adaptive"}
    return fields


class StrandsLanguageModel:
    def __init__(
        self,
        boto_session: boto3.Session,
        roles: dict[ModelRole, RoleModel],
        record_usage: Callable[[UsageEvent], None],
    ) -> None:
        self._session = boto_session
        self._roles = roles
        self._record = record_usage

    def _model(
        self,
        role: ModelRole,
        *,
        thinking: bool | None = None,
        spec: RoleModel | None = None,
        conversation: bool = False,
    ) -> BedrockModel:
        spec = spec or self._roles[role]
        fields = request_fields(spec, thinking=thinking)
        return _judged_as(
            BedrockModel(
                model_id=spec.invoke_id,
                boto_session=self._session,
                boto_client_config=_CLIENT_CONFIG,
                max_tokens=spec.max_tokens,
                additional_request_fields=fields,
                # System prompt and tools are cached. The messages: an agent's
                # conversation (re-sent every cycle) by Strands, at its last
                # durable block; a one-shot call only where it names a context
                # (_content places the points, which Strands leaves as placed).
                # "auto" does not recognize an application profile ARN as
                # Claude, so the format is named.
                cache_config=(
                    None
                    if _openai(spec)
                    else CacheConfig(
                        strategy="anthropic",
                        system_prompt_ttl=True,
                        tools_ttl=True,
                        messages_ttl=None if conversation else False,
                    )
                ),
            ),
            spec.model_label,
        )

    def _agent(self, model: BedrockModel, system: str, **kwargs: Any) -> Agent:
        return Agent(
            model=model,
            system_prompt=system,
            callback_handler=None,
            retry_strategy=ModelRetryStrategy(
                max_attempts=_ATTEMPTS, initial_delay=4, max_delay=60
            ),
            **kwargs,
        )

    def _usage(
        self,
        role: ModelRole,
        metrics: EventLoopMetrics,
        label: str | None = None,
        latency_ms: int | None = None,
    ) -> None:
        """One usage record per model cycle of the last invocation; the
        invocation's wall time (``latency_ms``) goes on its last cycle. Every
        cycle is recorded before a passed cost ceiling stops the run: the
        invocation is billed whole."""
        label = label or self._roles[role].model_label
        stage = current_stage()
        invocations = metrics.agent_invocations
        cycles = invocations[-1].cycles if invocations else []
        usages = [c.usage for c in cycles] or [metrics.accumulated_usage]
        stopped: TokenBudgetExceeded | None = None
        for k, usage in enumerate(usages):
            try:
                self._record(
                    UsageEvent(
                        stage=stage,
                        model_id=label,
                        input_tokens=int(usage.get("inputTokens", 0)),
                        output_tokens=int(usage.get("outputTokens", 0)),
                        cache_read_tokens=int(usage.get("cacheReadInputTokens", 0)),
                        cache_write_tokens=int(usage.get("cacheWriteInputTokens", 0)),
                        latency_ms=latency_ms if k == len(usages) - 1 else None,
                    )
                )
            except TokenBudgetExceeded as e:
                stopped = e
        if stopped is not None:
            raise stopped

    async def _invoke(
        self, agent: Agent, role: ModelRole, label: str, content: Any, **kwargs: Any
    ) -> tuple[Any, str, str]:
        """(result or None, text, stop reason) of one invocation, its usage
        recorded whatever happens. An answer cut at the output limit comes
        back with its partial text and ``"max_tokens"``."""
        started = time.monotonic()
        try:
            result = await agent.invoke_async(content, **kwargs)
        except MaxTokensReachedException:
            return None, _last_text(agent), "max_tokens"
        finally:
            elapsed = round((time.monotonic() - started) * 1000)
            self._usage(role, agent.event_loop_metrics, label, elapsed)
        return result, str(result), str(result.stop_reason)

    def _tries(self, role: ModelRole) -> list[tuple[RoleModel, bool | None]]:
        """The attempts of a call Bedrock's content filter may stop (a long
        answer about attacks, not on every attempt): the role's model again,
        the last time without thinking, then the role's fallback model."""
        spec = self._roles[role]
        tries: list[tuple[RoleModel, bool | None]] = [(spec, None)] * (
            1 + _FILTERED_RETRIES
        ) + [(spec, False)]
        if spec.fallback is not None:
            tries.append((spec.fallback, None))
        return tries

    async def structured(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        schema: type[SchemaT],
        context: ModelContext = "",
    ) -> SchemaT:
        stop = ""
        for n, (model, thinking) in enumerate(self._tries(role)):
            agent = self._agent(
                self._model(role, thinking=thinking, spec=model),
                system,
            )
            result, _, stop = await self._invoke(
                agent,
                role,
                model.model_label,
                _content(context, prompt),
                structured_output_model=schema,
                limits={"structured_output_attempts": _STRUCTURED_ATTEMPTS},
            )
            output = result.structured_output if result is not None else None
            if isinstance(output, schema):
                return output
            if stop != "content_filtered":
                break
            logger.warning(
                "%s structured call content-filtered (%s); attempt %d.",
                role,
                model.model_label,
                n + 2,
            )
        raise ValueError(
            f"No valid {schema.__name__} (stop reason {stop}; "
            f"{_STRUCTURED_ATTEMPTS} schema attempts per model tried)"
        )

    async def text(
        self, *, role: ModelRole, system: str, prompt: str, context: ModelContext = ""
    ) -> str:
        # Bedrock's content filter can stop a long answer about attacks
        # (jailbreaks, injections) mid-sentence, and not on every attempt:
        # the call is repeated, the last time without thinking, then made
        # with the role's fallback model.
        tries = self._tries(role)
        text, stop = "", ""
        for n, (model, thinking) in enumerate(tries):
            agent = self._agent(
                self._model(role, thinking=thinking, spec=model),
                system,
            )
            _, text, stop = await self._invoke(
                agent, role, model.model_label, _content(context, prompt)
            )
            if stop != "content_filtered" or n == len(tries) - 1:
                break
            logger.warning(
                "%s call content-filtered after %d characters (%s); attempt %d.",
                role,
                len(text),
                model.model_label,
                n + 2,
            )
        if stop not in _FINISHED or len(text.strip()) < 200:
            logger.warning(
                "%s call ended with %s and %d characters of text.",
                role,
                stop,
                len(text.strip()),
            )
        return ModelText(text, cut=stop not in _FINISHED)

    async def run_agent(
        self,
        *,
        role: ModelRole,
        system: str,
        prompt: str,
        tools: list[Callable[..., str]],
        limits: AgentLimits,
    ) -> AgentOutcome:
        agent = self._agent(
            self._model(role, conversation=True),
            system,
            tools=[tool(fn) for fn in tools],
        )
        request_limits: dict[str, int] = {"turns": limits.turns}
        if limits.total_tokens:
            request_limits["total_tokens"] = limits.total_tokens
        _, text, stop = await self._invoke(
            agent,
            role,
            self._roles[role].model_label,
            prompt,
            limits=request_limits,
        )
        return AgentOutcome(text=text, stop_reason=stop)


def _last_text(agent: Agent) -> str:
    """The text of the agent's last (partial) assistant message."""
    for message in reversed(agent.messages):
        if message.get("role") == "assistant":
            return "".join(
                str(block["text"])
                for block in message.get("content", [])
                if isinstance(block, dict) and "text" in block
            )
    return ""
