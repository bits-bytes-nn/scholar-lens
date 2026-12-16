"""Deterministic tag normalization against the blog's post conventions."""

from __future__ import annotations

import pytest

from scholar_lens.domain.conventions import GENERATED_SPECIFIC_TAGS
from scholar_lens.domain.tags import (
    format_tag,
    normalize_tags,
    tag_problem,
    unsupported_tags,
)
from tests.unit.conventions import bundled_conventions

SPEC = bundled_conventions()
WORDS = SPEC.tags.lowercase_words


class TestFormatTag:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("Pan-&-Scan Image Processing", "Pan-and-Scan-Image-Processing"),
            ("Public-Dataset-Only Training", "Public-Dataset-Only-Training"),
            ("Leiden-Algorithm-For-Text", "Leiden-Algorithm-for-Text"),
            (
                "Training-&amp;-Inference-Optimization",
                "Training-and-Inference-Optimization",
            ),
            ("Block-wise-k-bit-Quantization", "Block-wise-k-bit-Quantization"),
            ("Graph/RAG", "GraphRAG"),
            ("multi_token  prediction", "Multi-token-prediction"),
            ("On-Policy Distillation", "On-Policy-Distillation"),
            # The blog lint lowercases inner words only (lint-posts.rb line
            # 167): a last "In" or "On" is a particle.
            ("Opt In", "Opt-In"),
            ("Add-On", "Add-On"),
            ("Attention On Demand", "Attention-on-Demand"),
            # A leading "." or "+" fails its form (line 164).
            (".NET Runtime", "NET-Runtime"),
            ("+Plus", "Plus"),
        ],
    )
    def test_spelling(self, raw: str, expected: str) -> None:
        assert format_tag(raw, WORDS) == expected
        assert tag_problem(expected, WORDS) is None

    def test_yaml_on_is_a_word(self) -> None:
        assert "on" in WORDS


class TestNormalizeTags:
    def test_aliases_dedup_and_controlled_split(self) -> None:
        result = normalize_tags(
            ["Sparse Mixture of Experts", "Graph-RAG", "Quantization", "graphrag"],
            ["Llama", "Not-A-Controlled-Tag"],
            title="Some Paper",
            spec=SPEC,
        )
        assert result.specific == ["GraphRAG"]
        assert result.controlled == ["Llama", "Mixture-of-Experts", "Quantization"]
        assert result.tags == [
            "GraphRAG",
            "Llama",
            "Mixture-of-Experts",
            "Quantization",
        ]
        assert result.replaced["Sparse-Mixture-of-Experts"] == "Mixture-of-Experts"
        assert "Not-a-Controlled-Tag" in result.dropped

    def test_title_restatements_removed(self) -> None:
        title = "DeepSeek LLM: Scaling Open-Source Language Models with Longtermism"
        result = normalize_tags(
            [
                "Scaling Open-Source Language Models with Longtermism",
                "DeepSeek LLM",
                "Multi-Step Learning Rate Scheduler",
            ],
            ["DeepSeek"],
            title=title,
            spec=SPEC,
        )
        assert result.specific == ["Multi-Step-Learning-Rate-Scheduler"]
        assert result.controlled == ["DeepSeek"]

    def test_title_head_kept_when_the_blog_uses_it(self) -> None:
        result = normalize_tags(
            ["vLLM", "PagedAttention"],
            [],
            title="vLLM: Serving LLMs Fast",
            spec=SPEC,
            known_tags=["vLLM"],
        )
        assert result.specific == ["vLLM", "PagedAttention"]
        assert normalize_tags(
            ["vLLM", "PagedAttention"], [], title="vLLM: Serving LLMs Fast", spec=SPEC
        ).specific == ["PagedAttention"]

    def test_caps(self) -> None:
        result = normalize_tags(
            [f"Specific-Tag-{i}" for i in range(9)],
            SPEC.tags.controlled,
            title="T",
            spec=SPEC,
        )
        assert len(result.specific) == GENERATED_SPECIFIC_TAGS
        assert len(result.controlled) == SPEC.tags.max_controlled

    def test_no_controlled_tag_left_empty(self) -> None:
        # The validator turns this into an error; normalization does not invent one.
        assert normalize_tags(["Foo"], [], title="T", spec=SPEC).controlled == []


class TestUnsupportedTags:
    def test_phrase_or_acronym_counts(self) -> None:
        text = "We train with DPO and multi-token prediction."
        assert unsupported_tags(
            [
                "Direct-Preference-Optimization",
                "Multi-Token-Prediction",
                "Paged-Optimizers",
            ],
            text,
        ) == ["Paged-Optimizers"]

    @pytest.mark.parametrize(
        ("tag", "text", "supported"),
        [
            ("RAG", "Data storage layouts.", False),  # not inside a word
            ("Transformer", "Vision transformers scale.", True),  # plural
            ("Large-Language-Model", "We study large language models.", True),
            ("Agent", "An agentic workflow.", False),
            ("Mixture-of-Experts", "A sparse mixture of experts layer.", True),
        ],
    )
    def test_phrases_match_whole_words(
        self, tag: str, text: str, supported: bool
    ) -> None:
        assert (unsupported_tags([tag], text) == []) is supported


class TestSpellingAndStylizedNames:
    def test_reuses_blog_spelling_and_keeps_stylized_case(self) -> None:
        result = normalize_tags(
            ["Rotary position embedding", "vLLM", "Key–Value Cache"],
            ["Efficient-Attention"],
            title="T",
            spec=SPEC,
            known_tags=["Rotary-Position-Embedding"],
        )
        assert result.specific == [
            "Rotary-Position-Embedding",
            "vLLM",
            "Key-Value-Cache",
        ]


def test_a_post_without_a_controlled_tag_gets_a_note() -> None:
    from scholar_lens.domain.conventions import PostConventions
    from scholar_lens.domain.tags import controlled_tag_notes

    spec = PostConventions.model_validate(
        {
            "types": {"Paper Reviews": {"paper": True}},
            "topics": {"Language-Models": "/x.jpg"},
            "tags": {"controlled": ["Quantization"]},
            "languages": ["ko"],
        }
    )
    assert controlled_tag_notes(["LoRA", "Quantization"], spec) == []
    assert "no related reading" in controlled_tag_notes(["LoRA"], spec)[0]


def test_a_blog_without_controlled_tags_gets_no_controlled_tag_note() -> None:
    from scholar_lens.domain.conventions import PostConventions
    from scholar_lens.domain.tags import controlled_tag_notes

    spec = PostConventions.model_validate(
        {
            "types": {"Paper Reviews": {"paper": True}},
            "topics": {"Language-Models": "/x.jpg"},
            "tags": {"controlled": []},
            "languages": ["en"],
        }
    )
    assert controlled_tag_notes(["LoRA"], spec) == []
