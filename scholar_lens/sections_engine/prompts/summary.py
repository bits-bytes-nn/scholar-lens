"""Prompts for the five-question paper summary (PaperSummarizer): the
summary, its one shortening pass and its one targeted fix."""

from scholar_lens.adapters.bedrock.prompts.base import BasePrompt
from scholar_lens.domain.prompts.rules import (
    CITATION_KEY_RULES,
    EXCLUDED_CONTENT_RULES,
    HEADING_STRUCTURE_RULES,
    IMAGE_PATH_RULES,
    KOREAN_STYLE,
    MATH_RULES,
    PAPER_TABLE_RULES,
    STYLE_RULES,
    SUMMARY_DEPTH_RULES,
    SUPPLEMENTARY_CONTEXT_RULES,
    TABLE_RULES,
    VISUAL_RULES,
    template_literal,
)


class PaperSummaryPrompt(BasePrompt):
    input_variables: list[str] = [
        "content",
        "codebase_summary",
        "language",
        "translation_guideline",
    ]
    output_variables: list[str] = ["subtitle", "description", "summary", "urls"]

    system_prompt_template: str = """
    You are an AI/ML researcher who writes concise but substantive paper
    summaries for a technical blog. A reader should finish one in five minutes
    and still understand the core mechanism, the evidence for it, and its
    limits. You are precise, explain the hard part well, and never pad.
    """

    human_prompt_template: str = (
        """
    Summarize the paper below in {language}.

    <paper>
    {content}
    </paper>

    <official_codebase_summary>
    {codebase_summary}
    </official_codebase_summary>

    <translation_guideline>
    {translation_guideline}
    </translation_guideline>

    Structure (Markdown inside <summary>):
    1. Open with a blockquote of 2-3 lines in {language}: what the paper does,
       the key idea, and the headline result with its setting. It is published
       as the post's `## TL;DR` paragraph: plain prose only, no math, no
       label, and every number one the paper states, as the paper states it.
    2. Then exactly these five `##` sections (a Korean post uses the headings
       verbatim; any other language translates them, keeping the order):
       ## 연구 배경
       ## 제안 방법
       ## 구현 방식
       ## 실험 결과
       ## 의의와 한계

    Depth per section follows the paper, not a fixed ratio:
    - Motivation: brief — the gap in prior approaches, in a few sentences.
    - Solution and implementation: where most method papers need the most
      words — the core mechanism with intuition and its key equation. When an
      official codebase summary is provided, use it to make the
      implementation concrete (modules, defaults); never contradict the paper
      with it. Once the key equation is defined, every later mention (a
      callout included) uses that same form.
    - Results: the evidence for the main claim, with the 1-2 settings needed
      to read it. For benchmark or empirical
      papers this section carries the most weight.
    - Significance and limits: why it matters and at least one concrete
      limitation grounded in the paper (an assumption, an evaluation gap, a
      cost).
    Skip a section only if the paper has nothing for it.
    """
        + SUMMARY_DEPTH_RULES
        + SUPPLEMENTARY_CONTEXT_RULES
        + CITATION_KEY_RULES
        + HEADING_STRUCTURE_RULES
        + VISUAL_RULES
        + TABLE_RULES
        + PAPER_TABLE_RULES
        + IMAGE_PATH_RULES
        + template_literal(MATH_RULES)
        + STYLE_RULES
        + EXCLUDED_CONTENT_RULES
        + """
    Other outputs:
    - <subtitle>: the paper title translated into {language}, keeping model
      and method names (if {language} is the title's own language, or the
      translation would equal the title, a short descriptive subtitle instead).
    - <description>: the post's search snippet, one plain text paragraph of
      120-160 characters in {language}: no math, Markdown, links or tags. It
      opens with the model or method name as the paper writes it ("Tarnet
      7B는 …"), never with a generic opener ("대규모 언어 모델의 발전으로 …"),
      and says what the paper does and its headline result. Numbers only from
      the opening blockquote or the paper's abstract.
    - <urls>: links the paper itself gives (code, data, project page) as
      `[text](url)`, comma-separated, URLs copied verbatim from the paper; leave
      it empty if there are none.

    Output exactly:
    <subtitle>...</subtitle>
    <description>...</description>
    <summary>
    > ...

    ## 연구 배경
    ...
    </summary>
    <urls>...</urls>
    """
    )


class PaperSummaryShortenPrompt(BasePrompt):
    """One bounded pass that cuts an over-long summary down to size."""

    input_variables: list[str] = ["summary", "max_hangul", "language"]
    output_variables: list[str] = ["summary"]

    system_prompt_template: str = """
    You are a technical editor who shortens blog summaries without losing what
    matters: the core mechanism, its key equation and the headline result.
    """

    human_prompt_template: str = """
    The summary below is too long. Shorten its prose to at most {max_hangul}
    Hangul syllables. Cut secondary details and list items first, then trim
    sentences. Keep unchanged: the opening blockquote, every `##` heading,
    every image line, every $$ math expression, the results table and all
    numbers. Do not add anything new. Keep the {language} language, register
    and Markdown; a sentence you rewrite stays natural, never translationese.

    <summary>
    {summary}
    </summary>

    Output exactly:
    <summary>
    the shortened summary
    </summary>
    """


class PaperSummaryFixPrompt(BasePrompt):
    """One targeted fix of the publish blockers a generated summary has
    (``request`` is section_loop's targeted-fix order with the blockers)."""

    input_variables: list[str] = ["request", "summary", "language"]
    output_variables: list[str] = ["summary"]

    system_prompt_template: str = """
    You are a technical editor who fixes the named errors in a blog summary
    with the smallest possible edits.
    """

    human_prompt_template: str = (
        """
    {request}

    <summary>
    {summary}
    </summary>

    Keep the {language} language, register and Markdown. New or rewritten
    text follows these rules:
    """
        + template_literal(MATH_RULES)
        + KOREAN_STYLE
        + """
    Output exactly:
    <summary>
    the complete fixed summary
    </summary>
    """
    )
