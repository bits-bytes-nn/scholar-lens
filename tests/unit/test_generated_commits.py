"""Which blog commits this tool made (domain/publishing.py)."""

from __future__ import annotations

import pytest

from scholar_lens.domain.publishing import (
    generated_commit_message,
    is_generated_message,
)


@pytest.mark.parametrize(
    "message",
    [
        # Headlines the use cases wrote before the trailer (blog history).
        "feat: add paper review for 'GEPA: Reflective Prompt Evolution Can "
        "Outperform Reinforcement Learning'",
        "feat: Add paper review for 'QLoRA: Efficient Finetuning of Quantized LLMs'",
        "feat: add paper summary for 'Executable Code Actions Elicit Better LLM "
        "Agents'",
        "feat: add technical guide for 'Strands Agents SDK: The Agent Loop'",
        "feat: add paper survey 'Securing LLM Agents: From Prompt Injection to MCP'",
        generated_commit_message("fix: anything at all", "2401.12345"),
    ],
)
def test_generated(message: str) -> None:
    assert is_generated_message(message)


@pytest.mark.parametrize(
    "message",
    [
        # The owner's fixes on the tool's branches, under the same identity.
        "fix(post): ReWOO summary swaps the SOTUQA accuracies",
        "Polish Strands Agents guide: localize loop diagram, fix shared-agent claim",
        "feat: add search by subtitle",
        "feat: modified: for corrected posts",
        "feat: add figures for paper survey 'Securing LLM Agents'",
        # A generated headline a person extended is a person's commit.
        "feat: add paper review for 'X'\n\nAlso fix the figure caption.",
        "",
    ],
)
def test_not_generated(message: str) -> None:
    assert not is_generated_message(message)


def test_the_trailer_keeps_the_headline() -> None:
    message = generated_commit_message("feat: add paper review for 'X'\n", "x")
    assert message == "feat: add paper review for 'X'\n\nScholar-Lens-Artifact: x\n"
