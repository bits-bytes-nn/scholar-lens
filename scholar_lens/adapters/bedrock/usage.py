"""Token-usage accounting of the model calls in a run.

* :class:`TokenUsageTracker` — a LangChain callback (and the Strands
  adapter's recorder) that accumulates token counts and priced
  :class:`~scholar_lens.domain.usage.UsageEvent` records across every model
  call in a run.
* :class:`TokenBudgetGuard` — the token budget wiring of the LangChain
  generators: a pathological paper or a retry storm cannot run up unbounded
  spend (:class:`~scholar_lens.domain.usage.TokenBudgetExceeded`).

Accounting never fails a call.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from scholar_lens.domain.constants import HARD_BUDGET_MULTIPLE
from scholar_lens.domain.model_registry import (
    PRICE_VERSION,
    event_cost_usd,
    profile_source,
)
from scholar_lens.domain.usage import (
    RunUsage,
    TokenBudgetExceeded,
    UsageEvent,
    cost_ceiling_message,
)
from scholar_lens.domain.usage_context import current_stage

logger = logging.getLogger(__name__)


@dataclass
class TokenUsageTracker(BaseCallbackHandler):
    """Accumulates Bedrock token usage across all LLM calls in a run, and
    records each call (:class:`UsageEvent`, under the current
    :func:`~scholar_lens.domain.usage_context.usage_stage`) for cost tracking:
    one ``llm_usage`` JSON log line per call and ``JobResult.usage``."""

    input_tokens: int = 0
    output_tokens: int = 0
    call_count: int = 0
    # Priced per call, so tiered (long-prompt) rates apply to the right calls.
    cost_usd: float = 0.0
    events: list[UsageEvent] = field(default_factory=list)
    # Called after each recorded call (a Batch job's progress report).
    listener: Callable[[TokenUsageTracker, UsageEvent], None] | None = field(
        default=None, repr=False
    )
    _started: dict[Any, float] = field(default_factory=dict, repr=False)
    # The run's cost ceiling (:meth:`limit_cost`), checked after every
    # recorded call: the evidence engines' and the LangChain chains' around
    # them (guide research, paper reading, survey finalization) alike.
    max_cost_usd: float | None = None
    # LangChain swallows a callback's exception unless the handler sets
    # this: the ceiling must stop the chain that crossed it. The tracker
    # raises nothing else (accounting never fails a call).
    raise_error = True

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def on_chat_model_start(
        self, serialized: Any, messages: Any, **kwargs: Any
    ) -> None:  # noqa: ANN401
        self._started[kwargs.get("run_id")] = time.monotonic()

    def on_llm_start(
        self, serialized: Any, prompts: Any, **kwargs: Any
    ) -> None:  # noqa: ANN401
        self._started[kwargs.get("run_id")] = time.monotonic()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:  # noqa: ANN401
        self._priced(response, kwargs.get("run_id"))

    def _priced(
        self, response: Any, run_id: Any, outcome: str = "ok"
    ) -> None:  # noqa: ANN401
        """Count and price a response the model returned (and billed)."""
        usage = _extract_usage(response)
        self._count(usage.model_copy(update={"outcome": outcome}), run_id)

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        # A response cut at its output limit was returned and billed: its
        # usage counts toward the cost and the budgets like any other.
        if (result := getattr(error, "result", None)) is not None:
            self._priced(
                SimpleNamespace(llm_output=None, generations=[result.generations]),
                kwargs.get("run_id"),
                outcome="failed",
            )
            return
        # Tokens of a call that failed without a response are not reported;
        # the call is still counted so failure-heavy stages show up.
        self._record(
            UsageEvent(stage=current_stage(), model_id="unknown", outcome="failed"),
            kwargs.get("run_id"),
        )

    def _record(self, event: UsageEvent, run_id: Any) -> None:  # noqa: ANN401
        started = self._started.pop(run_id, None)
        if started is not None:
            event.latency_ms = int((time.monotonic() - started) * 1000)
        self.events.append(event)
        logger.info("llm_usage %s", event.model_dump_json())
        if self.listener is not None:
            try:
                self.listener(self, event)
            except Exception as e:  # noqa: BLE001 - a report never fails a call
                logger.warning("Usage listener failed: %s", e)

    def record(self, event: UsageEvent) -> None:
        """A call made outside LangChain (the Strands engine): priced and
        counted like a callback's."""
        self._count(event, None)

    def limit_cost(self, max_cost_usd: float | None) -> None:
        self.max_cost_usd = max_cost_usd

    def _count(self, event: UsageEvent, run_id: Any) -> None:  # noqa: ANN401
        """Count and price a call the model answered (and billed); the
        budget counts every token the model read, cached or not."""
        self.input_tokens += (
            event.input_tokens + event.cache_read_tokens + event.cache_write_tokens
        )
        self.output_tokens += event.output_tokens
        self.call_count += 1
        cost = event_cost_usd(event)
        self.cost_usd += cost
        self._record(event.model_copy(update={"cost_usd": round(cost, 6)}), run_id)
        # After the record: the call that crossed the ceiling is counted.
        if self.max_cost_usd and self.cost_usd > self.max_cost_usd:
            raise TokenBudgetExceeded(
                cost_ceiling_message(self.cost_usd, self.call_count, self.max_cost_usd)
            )

    def run_usage(self) -> RunUsage:
        return RunUsage.of(self.events, PRICE_VERSION)

    def estimated_cost_usd(self) -> float:
        """Estimated spend from list prices of the models actually called.
        Bedrock bills at its own rates, so treat this as an estimate."""
        return round(self.cost_usd, 4)

    def check_budget(
        self, max_total_tokens: int | None, max_cost_usd: float | None = None
    ) -> None:
        """Raise :class:`TokenBudgetExceeded` if over the configured token
        budget or cost ceiling."""
        if max_total_tokens and self.total_tokens > max_total_tokens:
            raise TokenBudgetExceeded(
                f"Token budget exceeded: {self.total_tokens} > {max_total_tokens} "
                f"(across {self.call_count} calls)."
            )
        if max_cost_usd and self.cost_usd > max_cost_usd:
            raise TokenBudgetExceeded(
                cost_ceiling_message(self.cost_usd, self.call_count, max_cost_usd)
            )


class TokenBudgetGuard:
    """Shared total-token budget wiring for the generation pipelines.

    The sections engine's ``PaperReviewer`` and ``PaperSummarizer`` locate the
    run's :class:`TokenUsageTracker` in their callback list and abort once
    cumulative spend passes ``max_total_tokens``; the survey plan's
    ``SurveyCalls`` aborts only past the hard ceiling below. Subclasses call :meth:`_init_token_budget` from
    ``__init__``; the paper writers call :meth:`_enforce_token_budget` before
    each model call.
    The survey plan and the review's late claim checks also use the soft
    limit (:meth:`_over_soft_token_budget`: past it they skip the optional
    checks); the survey plan aborts past the hard ceiling
    (:meth:`_enforce_hard_token_budget`). The evidence
    engines check their ceiling on every recorded call instead.
    """

    _token_tracker: TokenUsageTracker | None
    max_total_tokens: int | None
    max_cost_usd: float | None = None

    def _init_token_budget(
        self,
        callbacks: Sequence[BaseCallbackHandler] | None,
        max_total_tokens: int | None,
        max_cost_usd: float | None = None,
    ) -> None:
        self._token_tracker = next(
            (cb for cb in (callbacks or []) if isinstance(cb, TokenUsageTracker)),
            None,
        )
        self.max_total_tokens = max_total_tokens
        self.max_cost_usd = max_cost_usd

    def _enforce_token_budget(self) -> None:
        """Abort the run if the configured total-token budget or cost
        ceiling is exceeded."""
        if self._token_tracker is not None:
            self._token_tracker.check_budget(self.max_total_tokens, self.max_cost_usd)

    def _enforce_hard_token_budget(self) -> None:
        """Abort the run (``TokenBudgetExceeded``) once spend passes
        :data:`~scholar_lens.domain.constants.HARD_BUDGET_MULTIPLE` times the
        budget: the soft limit only skips the optional checks, this is the
        true cap so a runaway can't keep issuing writer calls."""
        if self._token_tracker is not None and self.max_total_tokens:
            self._token_tracker.check_budget(
                int(self.max_total_tokens * HARD_BUDGET_MULTIPLE)
            )

    def _over_soft_token_budget(self) -> bool:
        """Whether spend has reached the budget (the soft limit)."""
        return bool(
            self._token_tracker is not None
            and self.max_total_tokens
            and self._token_tracker.total_tokens >= self.max_total_tokens
        )


def _extract_usage(response: Any) -> UsageEvent:  # noqa: ANN401
    """The usage of a LangChain LLMResult as an event under the current
    stage, defensively. langchain-aws reports cached tokens inside
    ``input_tokens`` (``input_token_details``); they are split out here."""
    in_tok = out_tok = cache_read = cache_write = 0
    model = "unknown"
    try:
        llm_output = getattr(response, "llm_output", None) or {}
        usage = llm_output.get("usage") or llm_output.get("token_usage") or {}
        model = str(llm_output.get("model_id") or llm_output.get("model_name") or model)
        # Fall back to per-generation usage_metadata (Converse via langchain-aws).
        # ChatBedrockConverse._generate returns a ChatResult with NO llm_output,
        # so both the tokens AND the model id must come from the generation: the
        # id lives in message.response_metadata["model_name"] (set by langchain-
        # aws). Without this the whole run buckets under "unknown", and the cost
        # estimate falls back to the Opus rate.
        if not usage:
            for gen_list in getattr(response, "generations", []) or []:
                for gen in gen_list:
                    message = getattr(gen, "message", None)
                    meta = getattr(message, "usage_metadata", None)
                    if meta:
                        details = meta.get("input_token_details") or {}
                        read = int(details.get("cache_read") or 0)
                        # With a per-TTL breakdown langchain-aws reports
                        # the writes there and cache_creation as 0.
                        write = max(
                            int(details.get("cache_creation") or 0),
                            int(details.get("ephemeral_5m_input_tokens") or 0)
                            + int(details.get("ephemeral_1h_input_tokens") or 0),
                        )
                        cache_read += read
                        cache_write += write
                        in_tok += max(
                            int(meta.get("input_tokens", 0)) - read - write, 0
                        )
                        out_tok += int(meta.get("output_tokens", 0))
                    if model == "unknown":
                        resp_meta = getattr(message, "response_metadata", None) or {}
                        gen_model = resp_meta.get("model_name") or resp_meta.get(
                            "model_id"
                        )
                        if gen_model:
                            model = str(gen_model)
        else:
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            )
    except Exception as e:  # noqa: BLE001 - accounting must never break a call
        logger.debug("Could not extract token usage: %s", e)
    return UsageEvent(
        stage=current_stage(),
        # Reported by model, not by the kind's application profile ARN.
        model_id=profile_source(model),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
    )
