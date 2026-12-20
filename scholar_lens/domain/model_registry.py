"""Bedrock models the app calls: output limits, list prices, and the
application inference profiles they are invoked through."""

import logging

from pydantic import BaseModel, Field

from scholar_lens.domain.constants import EmbeddingModelId, LanguageModelId
from scholar_lens.domain.usage import UsageEvent

logger = logging.getLogger(__name__)


class EmbeddingModelInfo(BaseModel):
    max_sequence_length: int | None = Field(
        default=None,
        description="Maximum sequence length in characters that the model can process.",
    )


class LanguageModelInfo(BaseModel):
    context_window_size: int = Field(
        description="Context window in tokens as invoked (native window, or 1M "
        "when supports_1m_context_window enables the long-context beta)."
    )
    max_output_tokens: int = Field(
        description="Maximum number of tokens the model can generate in a single response."
    )
    input_price_per_mtok: float = Field(
        description="List price in USD per million input tokens (Anthropic's "
        "first-party rate for Claude, the Bedrock Global cross-region rate for "
        "GPT; costs derived from it are estimates)."
    )
    output_price_per_mtok: float = Field(
        description="List price in USD per million output tokens."
    )
    long_prompt_threshold: int | None = Field(
        default=None,
        description="Prompt size (input tokens) above which a call is billed at "
        "the long-prompt rates instead (tiered pricing); None = flat pricing.",
    )
    long_prompt_price_per_mtok: tuple[float, float] | None = Field(
        default=None,
        description="(input, output) USD per million tokens for long prompts.",
    )
    cache_read_price_multiple: float = Field(
        default=0.1,
        description="Prompt-cache reads as a multiple of the input price.",
    )
    supports_thinking: bool = Field(default=False)
    uses_adaptive_thinking: bool = Field(
        default=False,
        description=(
            "Uses thinking.type='adaptive' + output_config.effort instead of "
            "budget_tokens, and rejects sampling parameters (temperature/top_k)."
        ),
    )
    supports_1m_context_window: bool = Field(
        default=False,
        description="Needs the context-1m beta flag to reach a 1M window.",
    )
    reasoning_effort_field: bool = Field(
        default=False,
        description=(
            "OpenAI GPT shape: effort as reasoning.effort, no thinking switch, "
            "no Anthropic fields, and sampling parameters rejected."
        ),
    )
    supports_count_tokens: bool = Field(
        default=True,
        description="Bedrock CountTokens accepts the model (or its proxy).",
    )
    count_tokens_proxy: str | None = Field(
        default=None,
        description=(
            "Model id used for Bedrock CountTokens when this model is not itself "
            "supported by it. Its tokenizer can differ (Opus 4.7+ and the 5.x "
            "models emit up to ~1.35x as many tokens), so budgets computed from "
            "proxy counts carry a safety factor (see fit_text)."
        ),
    )


_EMBEDDING_MODEL_INFO: dict[EmbeddingModelId, EmbeddingModelInfo] = {
    EmbeddingModelId.TITAN_EMBED_V1: EmbeddingModelInfo(max_sequence_length=50000),
    EmbeddingModelId.TITAN_EMBED_V2: EmbeddingModelInfo(max_sequence_length=50000),
    EmbeddingModelId.EMBED_ENGLISH_V3: EmbeddingModelInfo(max_sequence_length=2048),
    EmbeddingModelId.EMBED_MULTILINGUAL_V3: EmbeddingModelInfo(
        max_sequence_length=2048
    ),
    # NOTE: add new models here
}

_SONNET_4_6 = LanguageModelId.CLAUDE_V4_6_SONNET.value


def _legacy(
    ctx: int,
    out: int,
    price: tuple[float, float],
    *,
    supports_thinking: bool = False,
    supports_1m_context_window: bool = False,
) -> LanguageModelInfo:
    """Pre-4.7 models: budget_tokens thinking and sampling parameters."""
    return LanguageModelInfo(
        context_window_size=ctx,
        max_output_tokens=out,
        input_price_per_mtok=price[0],
        output_price_per_mtok=price[1],
        supports_thinking=supports_thinking,
        supports_1m_context_window=supports_1m_context_window,
    )


def _adaptive(price: tuple[float, float], *, out: int = 128_000) -> LanguageModelInfo:
    """Claude 4.7+ generation: 1M context (via the beta flag, as live-validated
    on Bedrock), adaptive thinking."""
    return LanguageModelInfo(
        context_window_size=200_000,
        supports_1m_context_window=True,
        max_output_tokens=out,
        input_price_per_mtok=price[0],
        output_price_per_mtok=price[1],
        supports_thinking=True,
        uses_adaptive_thinking=True,
        count_tokens_proxy=_SONNET_4_6,
    )


def _gpt(
    price: tuple[float, float],
    long_price: tuple[float, float],
    *,
    ctx: int = 1_050_000,
    out: int = 128_000,
    cache_read: float = 0.05,
) -> LanguageModelInfo:
    """OpenAI GPT on Bedrock (Converse): effort as ``reasoning.effort``, no
    temperature, no CountTokens, prompts over 272K input tokens at the long
    rates. Prices are Bedrock's Global CRIS rates."""
    return LanguageModelInfo(
        context_window_size=ctx,
        max_output_tokens=out,
        input_price_per_mtok=price[0],
        output_price_per_mtok=price[1],
        long_prompt_threshold=272_000,
        long_prompt_price_per_mtok=long_price,
        cache_read_price_multiple=cache_read,
        supports_thinking=True,
        reasoning_effort_field=True,
        supports_count_tokens=False,
    )


_HAIKU_3 = (0.25, 1.25)
_SONNET_3 = (3.0, 15.0)
_OPUS_LEGACY = (15.0, 75.0)
_OPUS = (5.0, 25.0)
# (input, output) USD per million tokens assumed for an invoked id missing from
# the registry: the Opus 4.x list price, so an unknown model is not
# under-counted.
FALLBACK_PRICE_PER_MTOK = _OPUS
# Prompt-cache tokens are billed as a multiple of the input price: 5-minute
# writes at 1.25x; reads at the model's multiple (0.1x for most, 0.05x for
# Opus 5.5, 0.025x for Fable 5.1), this one for a model the registry lacks.
CACHE_READ_PRICE_MULTIPLE = 0.1
CACHE_WRITE_PRICE_MULTIPLE = 1.25
# Names the price table above; recorded with every run's usage so a cost
# estimate can be traced to (and re-priced from) the prices it used. Change
# it whenever a price changes.
PRICE_VERSION = "2026-12-17"

_LANGUAGE_MODEL_INFO: dict[LanguageModelId, LanguageModelInfo] = {
    LanguageModelId.CLAUDE_V3_HAIKU: _legacy(200_000, 4096, _HAIKU_3),
    LanguageModelId.CLAUDE_V3_SONNET: _legacy(200_000, 4096, _SONNET_3),
    LanguageModelId.CLAUDE_V3_OPUS: _legacy(200_000, 4096, _OPUS_LEGACY),
    LanguageModelId.CLAUDE_V3_5_HAIKU: _legacy(200_000, 8192, (0.8, 4.0)),
    LanguageModelId.CLAUDE_V4_5_HAIKU: _legacy(
        200_000,
        64_000,
        (1.0, 5.0),
        supports_thinking=True,
    ),
    # Tiered: prompts over 100K input tokens bill at $0.50/$2.50 per MTok.
    LanguageModelId.CLAUDE_V5_5_HAIKU: _adaptive((0.10, 0.50)).model_copy(
        update={
            "long_prompt_threshold": 100_000,
            "long_prompt_price_per_mtok": (0.50, 2.50),
        }
    ),
    LanguageModelId.CLAUDE_V3_5_SONNET: _legacy(200_000, 8192, _SONNET_3),
    LanguageModelId.CLAUDE_V3_5_SONNET_V2: _legacy(200_000, 8192, _SONNET_3),
    LanguageModelId.CLAUDE_V3_7_SONNET: _legacy(
        200_000, 64_000, _SONNET_3, supports_thinking=True
    ),
    LanguageModelId.CLAUDE_V4_SONNET: _legacy(
        200_000,
        64_000,
        _SONNET_3,
        supports_thinking=True,
        supports_1m_context_window=True,
    ),
    LanguageModelId.CLAUDE_V4_5_SONNET: _legacy(
        200_000,
        64_000,
        _SONNET_3,
        supports_thinking=True,
        supports_1m_context_window=True,
    ),
    # The 4.6 models still accept budget_tokens and sampling params, so they
    # keep the legacy request shape.
    LanguageModelId.CLAUDE_V4_6_SONNET: _legacy(
        200_000,
        64_000,
        _SONNET_3,
        supports_thinking=True,
        supports_1m_context_window=True,
    ),
    LanguageModelId.CLAUDE_V5_SONNET: _adaptive((2.0, 10.0)),
    LanguageModelId.CLAUDE_V5_5_SONNET: _adaptive((2.0, 10.0)),
    LanguageModelId.CLAUDE_V4_OPUS: _legacy(
        200_000,
        32_000,
        _OPUS_LEGACY,
        supports_thinking=True,
    ),
    LanguageModelId.CLAUDE_V4_1_OPUS: _legacy(
        200_000,
        32_000,
        _OPUS_LEGACY,
        supports_thinking=True,
    ),
    LanguageModelId.CLAUDE_V4_5_OPUS: _legacy(
        200_000, 64_000, _OPUS, supports_thinking=True
    ),
    LanguageModelId.CLAUDE_V4_6_OPUS: LanguageModelInfo(
        context_window_size=200_000,
        max_output_tokens=64_000,
        input_price_per_mtok=_OPUS[0],
        output_price_per_mtok=_OPUS[1],
        supports_thinking=True,
        supports_1m_context_window=True,
        count_tokens_proxy=_SONNET_4_6,
    ),
    LanguageModelId.CLAUDE_V4_7_OPUS: _adaptive(_OPUS),
    LanguageModelId.CLAUDE_V4_8_OPUS: _adaptive(_OPUS),
    LanguageModelId.CLAUDE_V5_5_OPUS: _adaptive((4.0, 20.0)).model_copy(
        update={"cache_read_price_multiple": 0.05}
    ),
    LanguageModelId.CLAUDE_V5_1_FABLE: _adaptive((10.0, 50.0)).model_copy(
        update={"cache_read_price_multiple": 0.025}
    ),
    # OpenAI on Bedrock, Global CRIS Standard rates (model cards, 2026-12-17).
    LanguageModelId.GPT_6_3_ASTRA: _gpt((8.0, 40.0), (16.0, 60.0), out=130_000),
    LanguageModelId.GPT_6_2_ASTRA: _gpt((8.0, 40.0), (16.0, 60.0)),
    LanguageModelId.GPT_6_2_SOL: _gpt((2.0, 10.0), (4.0, 15.0)),
    LanguageModelId.GPT_6_1_TERRA: _gpt((1.0, 5.0), (2.0, 7.5)),
    LanguageModelId.GPT_6_LUNA: _gpt((0.10, 0.50), (0.20, 0.75)),
    # NOTE: add new models here
}

# The model a family uses in place of each Claude tier (Opus, Sonnet,
# Haiku): ``model_family: gpt`` swaps every model the config leaves at its
# default. GPT-6.3 Astra is newer than 6.2 Astra but ships with no token
# quota in a new account; name it explicitly once the quota is granted.
FAMILY_EQUIVALENTS: dict[str, dict[LanguageModelId, LanguageModelId]] = {
    "claude": {},
    "gpt": {
        LanguageModelId.CLAUDE_V5_5_OPUS: LanguageModelId.GPT_6_2_ASTRA,
        LanguageModelId.CLAUDE_V5_5_SONNET: LanguageModelId.GPT_6_2_SOL,
        LanguageModelId.CLAUDE_V5_5_HAIKU: LanguageModelId.GPT_6_LUNA,
    },
}


# Application inference profile ARN -> the system-defined profile it copies,
# filled as the profiles are resolved, so a call reported under an ARN is
# priced as its model.
_PROFILE_SOURCES: dict[str, str] = {}
# Prefixes of Bedrock's cross-region inference profile ids.
# Cross-region inference-profile prefixes ("global.", "us.") and the vendor
# parts of a Bedrock model id: one list for every id normalizer.
PROFILE_PREFIXES = frozenset({"global", "us", "eu", "apac", "jp", "au", "ca", "us-gov"})
MODEL_VENDORS = ("anthropic", "openai")


def register_profile_source(profile_arn: str, system_profile_id: str) -> None:
    _PROFILE_SOURCES[profile_arn] = system_profile_id


def profile_source(invoked_id: str) -> str:
    """The system profile behind an application profile ARN; other ids as is."""
    return _PROFILE_SOURCES.get(invoked_id, invoked_id)


def model_info_for_invoked_id(invoked_id: str) -> LanguageModelInfo | None:
    """Registry entry for an id as Bedrock or LangChain reports it: with or
    without an inference-profile prefix (``global.``/``us.``) or ``anthropic.``."""

    def bare(value: str) -> str:
        # Without a cross-region prefix and the vendor ("global.openai.gpt-…",
        # "us.anthropic.claude-…", "claude-…" as LangChain may report it).
        value = value.rsplit("/", 1)[-1]  # an ARN's resource part
        head, _, rest = value.partition(".")
        if rest and head in PROFILE_PREFIXES:
            value = rest
        for vendor in MODEL_VENDORS:
            value = value.removeprefix(f"{vendor}.")
        return value

    target = bare(_PROFILE_SOURCES.get(invoked_id, invoked_id))
    for model_id, info in _LANGUAGE_MODEL_INFO.items():
        if bare(model_id.value) == target:
            return info
    return None


def event_cost_usd(event: UsageEvent) -> float:
    """List-price cost of one call, cache tokens at their multiples of the
    input price (the long-prompt tier is decided on all tokens read)."""
    read = event.input_tokens + event.cache_read_tokens + event.cache_write_tokens
    price_in, price_out = _prices(event.model_id, read)
    info = model_info_for_invoked_id(event.model_id)
    read_multiple = (
        info.cache_read_price_multiple if info else CACHE_READ_PRICE_MULTIPLE
    )
    return (
        event.input_tokens * price_in
        + event.cache_read_tokens * price_in * read_multiple
        + event.cache_write_tokens * price_in * CACHE_WRITE_PRICE_MULTIPLE
        + event.output_tokens * price_out
    ) / 1e6


def _prices(model_id: str, input_tokens: int) -> tuple[float, float]:
    info = model_info_for_invoked_id(model_id)
    if (
        info is not None
        and info.long_prompt_threshold is not None
        and info.long_prompt_price_per_mtok is not None
        and input_tokens > info.long_prompt_threshold
    ):
        return info.long_prompt_price_per_mtok
    return price_per_mtok(model_id)


def price_per_mtok(model_id: str) -> tuple[float, float]:
    """(input, output) USD per million tokens for an invoked model id."""
    info = model_info_for_invoked_id(model_id)
    if info is None:
        logger.debug("No price for model '%s'; using the fallback rate.", model_id)
        return FALLBACK_PRICE_PER_MTOK
    return info.input_price_per_mtok, info.output_price_per_mtok
