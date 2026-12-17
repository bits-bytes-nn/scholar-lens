"""GPT on Bedrock: registry lookups, prices and the model family switch."""

from __future__ import annotations

import pytest

from scholar_lens.configs import Config
from scholar_lens.domain.constants import LanguageModelId
from scholar_lens.domain.model_registry import (
    FAMILY_EQUIVALENTS,
    event_cost_usd,
    model_info_for_invoked_id,
)
from scholar_lens.domain.usage import UsageEvent


@pytest.mark.parametrize(
    "invoked",
    ["global.openai.gpt-6.2-sol", "us.openai.gpt-6.2-sol", "openai.gpt-6.2-sol"],
)
def test_a_gpt_profile_id_finds_its_model(invoked: str) -> None:
    info = model_info_for_invoked_id(invoked)
    assert info is not None and info.reasoning_effort_field
    assert info.input_price_per_mtok == 2.0


def test_claude_ids_still_resolve() -> None:
    for invoked in ("global.anthropic.claude-opus-5-5", "claude-opus-5-5"):
        info = model_info_for_invoked_id(invoked)
        assert info is not None and info.uses_adaptive_thinking


def test_a_long_gpt_prompt_bills_at_the_long_rates() -> None:
    short = UsageEvent(
        model_id="global.openai.gpt-6.2-astra", input_tokens=100_000, output_tokens=0
    )
    long = UsageEvent(
        model_id="global.openai.gpt-6.2-astra", input_tokens=300_000, output_tokens=0
    )
    assert event_cost_usd(short) == pytest.approx(0.8)
    assert event_cost_usd(long) == pytest.approx(300_000 * 16.0 / 1e6)


def test_the_gpt_family_swaps_every_claude_5_5_id() -> None:
    # The template names every key, so a named 5.5 id is swapped too; any
    # other id pins its own model.
    config = Config.model_validate(
        {
            "model_family": "gpt",
            "explanation": {
                "paper_synthesis_model_id": "anthropic.claude-opus-5-5",
                "paper_evaluation_model_id": "anthropic.claude-sonnet-4-6",
                "paper_finalization_model_id": "openai.gpt-6.1-terra",
            },
        }
    )
    assert config.explanation.paper_planning_model_id is LanguageModelId.GPT_6_2_ASTRA
    assert config.explanation.paper_synthesis_model_id is LanguageModelId.GPT_6_2_ASTRA
    assert (
        config.explanation.paper_evaluation_model_id
        is LanguageModelId.CLAUDE_V4_6_SONNET
    )
    assert (
        config.explanation.paper_finalization_model_id is LanguageModelId.GPT_6_1_TERRA
    )
    assert config.paper.figure_analysis_model_id is LanguageModelId.GPT_6_LUNA
    assert config.tech_guide.synopsis_model_id is LanguageModelId.GPT_6_2_SOL


def test_the_default_family_is_claude() -> None:
    assert (
        Config().explanation.paper_planning_model_id is LanguageModelId.CLAUDE_V5_5_OPUS
    )


def test_every_default_claude_model_has_a_gpt_counterpart() -> None:
    swap = FAMILY_EQUIVALENTS["gpt"]
    config = Config()
    for name in type(config).model_fields:
        section = getattr(config, name)
        for field, info in getattr(type(section), "model_fields", {}).items():
            if info.annotation is LanguageModelId:
                assert getattr(section, field) in swap, f"{name}.{field}"


def test_a_section_passed_in_is_not_changed_by_the_family() -> None:
    from scholar_lens.configs.config import Explanation

    mine = Explanation()
    config = Config(explanation=mine, model_family="gpt")
    assert mine.paper_planning_model_id is LanguageModelId.CLAUDE_V5_5_OPUS
    assert config.explanation.paper_planning_model_id is LanguageModelId.GPT_6_2_ASTRA


def test_gpt_profile_names_keep_the_version() -> None:
    from scholar_lens.domain.cost_allocation import application_profile_name

    names = {
        application_profile_name("p", "dev", "review", f"global.{m.value}")
        for m in LanguageModelId
        if m.value.startswith("openai.")
    }
    assert "p-dev-review-gpt-6-2-sol" in names
    assert len(names) == sum(
        1 for m in LanguageModelId if m.value.startswith("openai.")
    )
    assert (
        application_profile_name(
            "p", "dev", "review", "global.anthropic.claude-opus-5-5"
        )
        == "p-dev-review-claude-opus-5-5"
    )
