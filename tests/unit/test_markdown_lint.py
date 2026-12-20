"""Tests for the blog Markdown lint pass (auto-fixes + warnings)."""

from __future__ import annotations

import logging

import pytest

from scholar_lens.domain.markdown.links import LinkSources, verify_links
from scholar_lens.domain.markdown.lint import (
    drop_unknown_images,
    lint_markdown,
    publish_body,
    undefined_macros,
    unlink_dead_links,
    upgrade_http_links,
)
from tests.unit.conventions import bundled_conventions


@pytest.fixture
def _capture_app_logs():
    """The app loggers have propagate=False (so they won't reach caplog's
    root handler); enable propagation for the duration of a test so caplog
    sees the lint warnings."""
    loggers = [logging.getLogger(name) for name in ("app", "scholar_lens")]
    previous = [lg.propagate for lg in loggers]
    for lg in loggers:
        lg.propagate = True
    try:
        yield
    finally:
        for lg, value in zip(loggers, previous, strict=True):
            lg.propagate = value


class TestHeadingBlankLine:
    def test_inserts_blank_line_before_glued_heading(self) -> None:
        out = lint_markdown("some text\n## Section\nbody")
        assert "some text\n\n## Section" in out

    def test_leaves_already_spaced_heading(self) -> None:
        src = "some text\n\n## Section\nbody"
        assert lint_markdown(src) == src

    def test_does_not_touch_hash_inside_code_fence(self) -> None:
        src = "```python\nx = 1\n# a comment, not a heading\n```"
        assert lint_markdown(src) == src

    def test_first_line_heading_untouched(self) -> None:
        # No preceding line to glue to.
        src = "## Title\n\nbody"
        assert lint_markdown(src) == src


class TestPlaceholderTagEscaping:
    def test_bare_placeholder_escaped(self) -> None:
        out = lint_markdown("namespace 값이 <none>으로 표시됩니다.")
        assert "&lt;none&gt;" in out
        assert "<none>" not in out

    def test_multiple_placeholders_escaped(self) -> None:
        out = lint_markdown("서버는 <server-host>:<port> 형태.")
        assert "&lt;server-host&gt;" in out and "&lt;port&gt;" in out

    def test_placeholder_with_space_escaped(self) -> None:
        out = lint_markdown("kubectl --namespace <your namespace> 실행")
        assert "&lt;your namespace&gt;" in out

    def test_real_html_tags_untouched(self) -> None:
        src = "줄바꿈 <br> 과 위첨자 <sup>2</sup> 와 <kbd>Ctrl</kbd>."
        assert lint_markdown(src) == src

    def test_placeholder_in_inline_code_untouched(self) -> None:
        src = "값이 `<none>` 으로 표시됩니다."
        assert lint_markdown(src) == src

    def test_placeholder_in_code_fence_untouched(self) -> None:
        src = "```\nserver: <server-host>\n```"
        assert lint_markdown(src) == src

    def test_less_than_in_inline_math_untouched(self) -> None:
        src = r"부등식 \( a < b \) 는 그대로."
        assert lint_markdown(src) == src

    def test_markdown_escaped_placeholder_untouched(self) -> None:
        src = r"출력은 \<ANSWER\> 형식입니다."
        assert lint_markdown(src) == src

    def test_adjacent_inline_code_spans_are_protected(self) -> None:
        src = "태그 `<think>``</think>` 사이"
        assert lint_markdown(src) == src

    def test_url_autolink_not_escaped(self) -> None:
        # A GFM autolink is valid Markdown that renders as a link; escaping it
        # produces dead literal text. Must survive the placeholder escaper.
        src = "See <https://example.com/docs> for details."
        assert lint_markdown(src) == src

    def test_email_autolink_not_escaped(self) -> None:
        src = "Contact <user@example.com> please."
        assert lint_markdown(src) == src

    def test_placeholder_still_escaped_alongside_autolink(self) -> None:
        # The autolink survives; a real placeholder on the same line is escaped.
        out = lint_markdown("Use <your-namespace> at <https://ex.com>.")
        assert "&lt;your-namespace&gt;" in out
        assert "<https://ex.com>" in out


@pytest.mark.usefixtures("_capture_app_logs")
class TestPipeInMath:
    def test_bare_pipe_in_math_warns_not_rewritten(self, caplog) -> None:
        # NOT auto-rewritten (\vert would break \left|, array{c|c}); warn instead.
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            out = lint_markdown(r"prob $$P(a|b)$$ here")
        assert out == r"prob $$P(a|b)$$ here"  # text unchanged
        assert any("bare '|'" in r.message for r in caplog.records)

    def test_left_right_delimiters_not_broken(self, caplog) -> None:
        # The whole point: a \vert rewrite would corrupt these — confirm we don't.
        src = r"$$\left| x \right| + \begin{array}{c|c} a & b \end{array}$$"
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            assert lint_markdown(src) == src

    def test_no_warning_when_no_bare_pipe(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"clean \(P(a \mid b)\) here")
        assert not any("bare '|'" in r.message for r in caplog.records)


@pytest.mark.usefixtures("_capture_app_logs")
class TestWarnings:
    def test_single_dollar_math_warns(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"inline \(x_1\) ok but $y_2$ bad")
        assert any("single-$" in r.message for r in caplog.records)

    def test_currency_in_code_does_not_warn(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"the price `$5` is fine")
        assert not any("single-$" in r.message for r in caplog.records)

    def test_fragile_math_env_and_bm_warn(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"$$\begin{align} a &= b \end{align}$$ and \(\bm{x}\)")
        msgs = " ".join(r.message for r in caplog.records)
        assert "render poorly" in msgs

    def test_aligned_env_does_not_warn(self, caplog) -> None:
        # The recommended \begin{aligned} form must NOT trigger the fragile warning.
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"$$\begin{aligned} a &= b \end{aligned}$$")
        assert not any("render poorly" in r.message for r in caplog.records)

    def test_standard_macros_do_not_warn(self, caplog) -> None:
        # Base-MathJax macros (and unknown-but-not-flagged ones) must not warn —
        # we only flag the explicit known-undefined set, never allowlist base.
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"math \(\alpha + \frac{a}{b} + \mathbb{R}\)")
        assert not any("render as red raw text" in r.message for r in caplog.records)

    def test_known_undefined_macro_warns(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(r"math $$a \coloneqq b$$")
        assert any("coloneqq" in r.message for r in caplog.records)

    @pytest.mark.parametrize(
        "defined", [(), ("llbracket", "rrbracket", "textsc"), ("coloneqq",)]
    )
    def test_only_macros_the_runs_conventions_define_do_not_warn(
        self, caplog, defined: tuple[str, ...]
    ) -> None:
        # The macros come from the run's conventions (the blog's, passed in),
        # not from a file the domain reads.
        markdown = r"math $$\llbracket x \rrbracket \textsc{a} \coloneqq$$"
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(markdown, defined_macros=defined)
        warned = " ".join(
            r.message for r in caplog.records if "does not define" in r.message
        )
        for macro in ("llbracket", "rrbracket", "textsc", "coloneqq"):
            assert (f"'{macro}'" in warned) is (macro not in defined)

    def test_defined_macros_come_from_the_conventions(self) -> None:
        # post_conventions.yml math.defined_macros (the blog's head.html list).
        defined = bundled_conventions().math.defined_macros
        assert {"llbracket", "rrbracket", "textsc"} <= set(defined)
        assert not undefined_macros(defined) & set(defined)
        assert "coloneqq" in undefined_macros(defined)

    def test_dead_links_keep_only_their_text(self) -> None:
        src = (
            "see [appendix](부록 비교 참조) and [](../_images/a.svg)\n\n"
            "[](https://x.dev/a.svg) [p](https://arxiv.org/abs/1) [q](/posts/x) "
            "[a](#s) [m](mailto:a@b.dev) `[c](../x)`"
        )
        assert lint_markdown(src) == (
            "see appendix and \n\n"
            " [p](https://arxiv.org/abs/1) [q](/posts/x) [a](#s) "
            "[m](mailto:a@b.dev) `[c](../x)`"
        )

    def test_a_linked_image_keeps_the_image(self) -> None:
        img = "![arch](https://x.dev/a.svg)"
        assert unlink_dead_links(f"[{img}](../_images/a.svg)") == img
        linked = f"[{img}](https://x.dev/a.svg)"
        assert unlink_dead_links(linked) == linked


# Fourier and convolution notation: brackets then parentheses, never a link.
MATH_WITH_LINK_SHAPES = [
    pytest.param(
        "$$\\mathcal{F}[f](\\omega) = \\hat{f}(\\omega)$$", id="display-fourier"
    ),
    pytest.param(
        "$$\n(f * g)[n](k) = \\sum_m f[m] g[n - m]\n$$", id="display-block-conv"
    ),
    pytest.param("식 \\(\\mathcal{F}[f](\\omega)\\) 참고", id="paren-fourier"),
    pytest.param("\\[\n(f * g)[n](k)\n\\]", id="bracket-conv"),
    pytest.param("$\\mathcal{F}[f](\\omega)$", id="dollar-fourier"),
    pytest.param("$(f * g)[n](k)$", id="dollar-conv"),
]


class TestLinkRewritesLeaveMath:
    @pytest.mark.parametrize("math", MATH_WITH_LINK_SHAPES)
    def test_dead_link_rewrite(self, math: str) -> None:
        text = f"변환\n\n{math}\n\n뒤 [x](bad target)"
        assert unlink_dead_links(text) == f"변환\n\n{math}\n\n뒤 x"

    @pytest.mark.parametrize("math", MATH_WITH_LINK_SHAPES)
    def test_lint_markdown(self, math: str) -> None:
        # Delimiters may be normalized to $$; the bracket-paren pair stays.
        fixed = lint_markdown(f"a\n\n{math}\n\nb", warn=False)
        assert "[f](\\omega)" in fixed or "[n](k)" in fixed

    def test_link_verification(self) -> None:
        # What the blog renders as math is no link; a single "$" renders as
        # text, so an absolute link between two of them is live and checked.
        math = "$$[x](https://arxiv.org/abs/1912.03356)$$"
        assert verify_links(math, LinkSources()) == (math, [])
        text = "$\\hat{y}[y](https://arxiv.org/abs/1912.03356)$"
        assert verify_links(text, LinkSources())[1] == [
            "https://arxiv.org/abs/1912.03356"
        ]

    @pytest.mark.parametrize("math", MATH_WITH_LINK_SHAPES)
    def test_image_rewrites(self, math: str) -> None:
        text = f"{math.replace('[f]', '![f]').replace('[n]', '![n]')}"
        assert drop_unknown_images(text, set()) == text

    def test_currency_is_no_math(self) -> None:
        assert unlink_dead_links("$5 [x](bad target) $10") == "$5 x $10"


def test_lint_is_idempotent() -> None:
    src = "text\n## H\nbody with \\(P(a|b)\\)"
    once = lint_markdown(src)
    assert lint_markdown(once) == once


@pytest.mark.usefixtures("_capture_app_logs")
class TestBodyAutoFixes:
    def test_envelope_tags_removed_outside_code(self) -> None:
        out = lint_markdown("body\n</explanation>\n`<summary>` stays")
        assert "</explanation>" not in out
        assert "`<summary>`" in out

    def test_h1_becomes_h2_and_other_levels_stay(self) -> None:
        # Shifting every level would turn "## TL;DR" into "###" and fail the
        # blog's "starts with ## TL;DR" rule.
        out = lint_markdown("## TL;DR\n\n# Title\n\n## Part\n\ntext")
        assert out.startswith("## TL;DR") and "\n## Title" in out
        assert "\n## Part" in out and "###" not in out

    def test_no_h1_leaves_headings(self) -> None:
        src = "## A\n\n### B"
        assert lint_markdown(src) == src

    def test_hash_comment_in_code_is_not_a_heading(self) -> None:
        src = "## A\n\n```python\n# comment\n```"
        assert lint_markdown(src) == src


class TestDropUnknownImages:
    def test_keeps_known_and_drops_invented(self) -> None:
        md = (
            "![a](https://arxiv.org/html/2106.09685) ![b](fig_1.png) ![c](/x/fig_2.png)"
        )
        out = drop_unknown_images(md, {"/tmp/p/figures/fig_1.png", "fig_2.png"})
        assert "arxiv.org/html" not in out
        assert "![b](fig_1.png)" in out and "![c](/x/fig_2.png)" in out

    def test_images_in_code_untouched(self) -> None:
        md = "`![x](nowhere.png)`"
        assert drop_unknown_images(md, set()) == md

    def test_arxiv_figures_need_the_same_paper_in_any_version(self) -> None:
        known = {"https://arxiv.org/html/2106.09685v2/x1.png"}
        md = (
            "![a](https://arxiv.org/html/2106.09685v1/x1.png) "
            "![b](https://arxiv.org/html/2999.99999v1/x1.png)"
        )
        out = drop_unknown_images(md, known)
        # The same figure in another version points at the fetched source.
        assert out.strip() == "![a](https://arxiv.org/html/2106.09685v2/x1.png)"

    def test_a_figure_is_shown_once(self) -> None:
        known = {"https://arxiv.org/html/2106.09685v2/x1.png"}
        md = (
            "![first](https://arxiv.org/html/2106.09685v2/x1.png)\n\ntext\n\n"
            "![again](https://arxiv.org/html/2106.09685v1/x1.png)"
        )
        out = drop_unknown_images(md, known)
        # The repeat is caught after it is pointed at the fetched source.
        assert "![first]" in out and "again" not in out and "text" in out


class TestFillImageAlts:
    def test_caption_without_label_becomes_alt(self) -> None:
        from scholar_lens.domain.markdown.lint import fill_image_alts

        out = fill_image_alts(
            "![](https://arxiv.org/html/x/x1.png)\n![kept](/a.png)\n![](/u.png)",
            {"x1.png": "Figure 6: Subspace similarity between A_r=8 and A_r=64."},
            "LoRA",
            korean=False,
        )
        assert (
            "![Subspace similarity between A_r=8 and A_r=64.](https://arxiv.org/html/x/x1.png)"
            in out
        )
        assert "![kept](/a.png)" in out
        assert "![LoRA](/u.png)" in out


class TestFigureMarkersToImages:
    def test_marker_becomes_image_with_caption_alt(self) -> None:
        from scholar_lens.domain.markdown.lint import figure_markers_to_images

        text = (
            '앞 문장.\n[Image: alt="Refer to caption", src="https://arxiv.org/html/x/a.png", '
            'caption="Subspace similarity between two ranks. More detail."]\n뒤 문장.'
        )
        out = figure_markers_to_images(text)
        assert "[Image:" not in out
        assert (
            "![Subspace similarity between two ranks.](https://arxiv.org/html/x/a.png)"
            in out
        )

    def test_markers_inside_code_are_kept(self) -> None:
        from scholar_lens.domain.markdown.lint import figure_markers_to_images

        text = '`[Image: alt="a", src="b.png"]`'
        assert figure_markers_to_images(text) == text


def test_marker_in_table_row_stays_on_the_row() -> None:
    from scholar_lens.domain.markdown.lint import figure_markers_to_images

    row = '| [Image: alt="cat", src="https://x/a.png", caption="c"] | A cat |'
    assert figure_markers_to_images(row) == "| ![cat](https://x/a.png) | A cat |"


def test_heading_level_jumps_are_closed() -> None:
    src = "## TL;DR\n\n#### Deep\n\n##### Deeper\n\n## Next\n\n```\n#### code\n```"
    out = lint_markdown(src)
    assert "\n### Deep\n" in out and "\n#### Deeper\n" in out
    assert "#### code" in out and out.startswith("## TL;DR")


def test_heading_moves_are_silent_with_warn_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        out = lint_markdown("## TL;DR\n\n#### Deep", warn=False)
    assert "\n### Deep" in out
    assert "moved to level" not in caplog.text


def test_a_same_named_image_on_another_host_is_dropped() -> None:
    known = {
        "https://docs.x.io/img/arch.png",
        "https://cdn.x.io/a.png?v=2",
        "/tmp/p/figures/fig_1.png",
        "https://arxiv.org/html/2106.09685v2/x1.png",
    }
    md = (
        "![a](https://evil.example/arch.png) ![b](https://docs.x.io/img/arch.png) "
        "![c](https://cdn.x.io/a.png) ![d](figures/fig_1.png) "
        "![e](https://arxiv.org/html/2106.09685/x1.png)"
    )
    out = drop_unknown_images(md, known)
    assert "evil.example" not in out
    for kept in ("docs.x.io/img/arch.png", "cdn.x.io/a.png", "fig_1.png", "x1.png"):
        assert kept in out


@pytest.mark.parametrize(
    "src",
    [
        "다음을 실행합니다.\n\n    vllm serve <model-name> --port 8000\n\n끝.",
        "> ```bash\n> vllm serve <model>\n> ```",
    ],
)
def test_placeholders_in_indented_or_quoted_code_are_not_escaped(src: str) -> None:
    assert lint_markdown(src) == src


@pytest.mark.parametrize(
    "src,kept",
    [  # an open "<" in prose never pairs with a ">" on a later line or in code
        ("조건 k<n 일 때 성립합니다.\n\n> **참고:** 인용입니다.", "> **참고:**"),
        ("조건 k<n 일 때 성립합니다.\n\n코드 `x > y` 를 보세요.", "`x > y`"),
        ("타입은 List<T 처럼 씁니다.\n\n- 항목 `a -> b`", "`a -> b`"),
    ],
)
def test_open_angle_bracket_does_not_escape_later_lines(src: str, kept: str) -> None:
    assert kept in lint_markdown(src, warn=False)


def test_publish_body_is_idempotent_with_an_unboxed_callout() -> None:
    from scholar_lens.domain.markdown.lint import MAX_CALLOUTS, publish_body

    callouts = "\n\n".join(f"> **핵심:** 요점 {i}." for i in range(MAX_CALLOUTS))
    src = callouts + "\n\n> **핵심:** 아래 식\n> $$\n> a = b\n> $$\n> 설명\n"
    once = publish_body(src, warn=False)
    assert publish_body(once, warn=False) == once


def test_bos_eos_tokens_are_escaped_not_strikethrough() -> None:
    from scholar_lens.domain.markdown.lint import lint_markdown

    out = lint_markdown("BOS 토큰 <s>를 문장 앞에, EOS 토큰 </s>를 끝에 붙입니다.")
    assert "&lt;s&gt;" in out and "&lt;/s&gt;" in out


def test_chat_template_tokens_become_inline_code() -> None:
    out = lint_markdown("모델은 <|im_start|> 토큰을 씁니다.", warn=False)
    assert out == "모델은 `<|im_start|>` 토큰을 씁니다."
    assert lint_markdown(out, warn=False) == out
    kept = "$$\\text{<|x|>}$$ 와 `<|eot_id|>`"
    assert lint_markdown(kept, warn=False) == kept


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "| a | b |\n|---|---|\n| 1 | 2 |\n표 아래입니다.",
            "| 1 | 2 |\n\n표 아래입니다.",
        ),
        ("표 위입니다.\n| a | b |\n|---|---|\n| 1 | 2 |", "표 위입니다.\n\n| a | b |"),
    ],
)
def test_tables_glued_to_text_get_blank_lines(text: str, expected: str) -> None:
    out = lint_markdown(text, warn=False)
    assert expected in out and lint_markdown(out, warn=False) == out


def test_summary_tags_are_removed_even_inside_details() -> None:
    # kramdown renders a bare <summary> inside <details> as a broken page, and
    # no prompt asks for <details>: the tag is stripped like any leaked one.
    out = lint_markdown(
        "<details>\n<summary>펼치기</summary>\n\n내용\n</details>", warn=False
    )
    assert "<summary>" not in out and "</summary>" not in out
    assert "</summary>" not in lint_markdown("본문 </summary>", warn=False)


def test_table_glued_under_a_list_item_stays_in_the_item() -> None:
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    out = lint_markdown(
        f"1. 첫 단계입니다.\n{table}\n2. 둘째 단계입니다.\n", warn=False
    )
    assert "\n   | a | b |\n   | --- | --- |\n   | 1 | 2 |\n" in out
    assert "\n2. 둘째 단계입니다." in out and lint_markdown(out, warn=False) == out


def test_table_attribute_line_stays_attached() -> None:
    out = lint_markdown(
        "앞 문장.\n| a | b |\n| --- | --- |\n| 1 | 2 |\n{: .wide}\n", warn=False
    )
    assert "| 1 | 2 |\n{: .wide}" in out


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        (
            "[a](http://a.b/x) and ![b](HTTP://a.b/y.png)",
            "[a](https://a.b/x) and ![b](https://a.b/y.png)",
        ),
        ("<http://a.b> and [c](//a.b/c)", "<https://a.b> and [c](https://a.b/c)"),
        (
            '<a href="http://a.b">x</a> <img src="//a.b/i.png" srcset="http://a.b/1.png 1x, http://a.b/2.png 2x">',
            '<a href="https://a.b">x</a> <img src="https://a.b/i.png" srcset="https://a.b/1.png 1x, https://a.b/2.png 2x">',
        ),
        ("[ref]: http://a.b/r", "[ref]: https://a.b/r"),
        # Code, a footnote and a bare URL (no link to kramdown) are left alone.
        (
            "`curl http://localhost:8000` and [x](http://a.b)",
            "`curl http://localhost:8000` and [x](https://a.b)",
        ),
        (
            "```bash\ncurl http://localhost:8000\n```",
            "```bash\ncurl http://localhost:8000\n```",
        ),
        (
            "text.\n\n    curl http://localhost:8000",
            "text.\n\n    curl http://localhost:8000",
        ),
        ("[^1]: http://a.b and http://c.d", "[^1]: http://a.b and http://c.d"),
        # A link showing its own URL shows the upgraded one.
        ("[http://a.b/x](http://a.b/x)", "[https://a.b/x](https://a.b/x)"),
    ],
)
def test_http_links_are_upgraded(src: str, expected: str) -> None:
    assert upgrade_http_links(src) == expected
    assert upgrade_http_links(expected) == expected


@pytest.mark.parametrize(
    "src,expected",
    [
        (
            "본문입니다.\n\n> ```python\n> x = 1\n\n다음 문단입니다.\n",
            "본문입니다.\n\n> ```python\n> x = 1\n> ```\n\n다음 문단입니다.\n",
        ),
        ("> ```python\n> x = 1", "> ```python\n> x = 1\n> ```"),
        # A closed quoted fence and a bare fence are left alone.
        ("> ```\n> a\n> ```\n", "> ```\n> a\n> ```\n"),
        ("```\n> a\n```\n", "```\n> a\n```\n"),
    ],
)
def test_quoted_fences_close_where_their_blockquote_ends(
    src: str, expected: str
) -> None:
    from scholar_lens.domain.markdown.lint import close_quoted_fences
    from scholar_lens.domain.markdown.math import blog_unclosed_fence_lines

    fixed = close_quoted_fences(src)
    assert fixed == expected
    assert blog_unclosed_fence_lines(fixed.split("\n")) == []


@pytest.mark.parametrize(
    "html",
    [
        '<img src=x onerror="fetch(1)">',
        "<script src=https://evil.example/x.js></script>",
        '<a href="javascript:alert(1)">x</a>',
        '<iframe src="data:text/html,<b>x</b>"></iframe>',
        "<IMG SRC=x ONLOAD=alert(1)>",
    ],
)
def test_active_html_in_prose_is_published_as_text(html: str) -> None:
    # An attack a security paper quotes is text on the blog, whoever wrote it.
    from scholar_lens.domain.evidence_draft import quote_for_prompt
    from scholar_lens.domain.markdown.lint import publish_body
    from scholar_lens.domain.prompt_safety import strip_defanging

    for body in (f"## A\n\n공격은 {html} 입니다.\n", quote_for_prompt(html)):
        out = publish_body(strip_defanging(f"## A\n\n{body}\n"), warn=False)
        assert "<img" not in out.lower() and "<script" not in out.lower()
        assert "javascript:" not in out.lower() or "&lt;" in out


def test_plain_html_the_blog_allows_stays_markup() -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    body = '## A\n\n<img src="/assets/a.png" alt="그림"> 와 <sup>2</sup>\n'
    out = publish_body(body, warn=False)
    assert '<img src="/assets/a.png" alt="그림">' in out and "<sup>2</sup>" in out


@pytest.mark.parametrize(
    "html",
    [
        "<img src=x\nonerror=alert(1)>",
        '<a\nhref="javascript:alert(1)">x</a>',
        "<svg/onload=alert(1)>",
        '<img src="x"/onerror=alert(1)>',
        '<a href="java&#x73;cript:alert(1)">x</a>',
        '<a href="javascript&colon;alert(1)">x</a>',
        '<a href="java&#9;script:alert(1)">x</a>',
        '<iframe srcdoc="&lt;script&gt;alert(1)&lt;/script&gt;"></iframe>',
        "<object data=x.swf></object>",
        "<form action=javascript:alert(1)><button>b</button></form>",
        '<meta http-equiv="refresh" content="0;url=https://evil.example">',
    ],
)
def test_active_html_bypasses_are_published_as_text(html: str) -> None:
    from scholar_lens.domain.markdown.lint import escape_active_html, publish_body

    out = publish_body(f"## A\n\n공격 예: {html} 끝.\n", warn=False)
    # Every tag left in the output is inert.
    import re

    # (A tag the escaping would change is an active one.)
    tags = re.findall(r"</?[A-Za-z][^<>]*>", out)
    assert all(escape_active_html(t) == t for t in tags)


def test_a_reference_link_with_a_script_target_points_nowhere() -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    out = publish_body("## A\n\n[x][1] 참고.\n\n[1]: javascript:alert(1)\n", warn=False)
    assert "javascript:" not in out


@pytest.mark.parametrize(
    "markup",
    [
        '<img src="https://example.org/a.png" alt="그림">',
        '<a href="https://example.org/onboarding">안내</a>',
        '<iframe src="https://www.youtube.com/embed/x" allowfullscreen></iframe>',
        '<span title="based on=y">t</span>',
    ],
)
def test_inert_html_the_blog_allows_stays(markup: str) -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    assert markup in publish_body(f"## A\n\n{markup}\n", warn=False)


def test_code_keeps_active_html_as_written() -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    body = "## A\n\n`<img src=x onerror=alert(1)>`\n\n```html\n<script>alert(1)</script>\n```\n"
    out = publish_body(body, warn=False)
    assert (
        "`<img src=x onerror=alert(1)>`" in out and "<script>alert(1)</script>" in out
    )


@pytest.mark.parametrize(
    "markdown, gone",
    [
        # A quoted ">" does not end the tag a browser reads.
        ('<a href="x>" onmouseover="alert(1)">hi</a>', 'onmouseover="alert(1)">'),
        ("<a href='x>' onmouseover='alert(1)'>hi</a>", "onmouseover='alert(1)'>"),
        # kramdown attribute lists that set attributes.
        ('[x](https://a.com){: onclick="alert(1)"}', '{: onclick="alert(1)"}'),
        ('para\n{: onmouseover="alert(1)"}', "\n{: onmouseover"),
        # An attribute list across a line break.
        ('para\n{: \nonclick="alert(1)"}', "{: "),
        ('*x*{: \nonmouseover="alert(1)"}', "{: "),
        ('{:evil: \nonclick="alert(1)"}\n\npara\n{: evil}', "{:"),
        # Brackets in the link text, definitions in a quote or a list.
        ("[a [b] c](javascript:alert(1))", "(javascript:"),
        ("> [r]: javascript:alert(1)\n\n[x][r]", "]: javascript:"),
        ("- [r]: javascript:alert(1)\n\n[x][r]", "]: javascript:"),
        ("![x](javascript:alert(1))", "(javascript:"),
    ],
)
def test_kramdown_bypasses_are_inert(markdown: str, gone: str) -> None:
    import re

    from scholar_lens.domain.markdown.lint import publish_body

    out = publish_body(f"## A\n\n{markdown}\n", warn=False)
    if gone.lstrip("\n").startswith("{:"):
        # An attribute list that sets attributes is escaped: kramdown shows it.
        assert not re.search(r"(?<!\\)\{:[^}]*=", out)
    else:
        assert gone not in out


@pytest.mark.parametrize(
    "markup",
    [
        '<img src="data:image/png;base64,iVBORw0KGgo=" alt="점">',
        '<a href="tel:+82-2-0000-0000">전화</a>',
        "표\n{: .wide #t1}",
    ],
)
def test_safe_schemes_and_class_lists_stay(markup: str) -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    assert markup in publish_body(f"## A\n\n{markup}\n", warn=False)


@pytest.mark.parametrize(
    "markdown",
    [
        "[x][a]\n\n[a]: &#106;avascript:alert(1)",
        "[x][a]\n\n[a]: javascript&#58;alert(1)",
        "[x][a]\n\n[a]: javascript&colon;alert(1)",
        '[x][a]\n\n[a]: <&#x6a;avascript:alert(1)> "t"',
        "> [a]: &#118;bscript:x\n\n[x][a]",
        "![i](&#106;avascript:alert(1))",
        "[x][a]\n\n[a]: &amp;#106;avascript:alert(1)",
    ],
)
def test_entity_encoded_targets_are_judged_decoded(markdown: str) -> None:
    import html

    from scholar_lens.domain.markdown.lint import publish_body

    out = html.unescape(
        html.unescape(publish_body(f"## A\n\n{markdown}\n", warn=False))
    )
    assert "javascript:" not in out.lower() and "vbscript:" not in out.lower()


def test_a_markdown_tel_link_stays_a_link() -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    assert "[전화](tel:+82-2-0000)" in publish_body(
        "## A\n\n[전화](tel:+82-2-0000)\n", warn=False
    )


@pytest.mark.parametrize(
    "markdown",
    [
        # Openers kramdown prints as text must not hide the tag after them.
        '<?x <img src=x onerror="alert(1)">',
        'Use <!x to start <a href="javascript:alert(1)">x</a>',
        '</x <a href="javascript:alert(1)">x</a>',
        '<!-- <a href="javascript:alert(1)">x</a>',
        # An escaped backtick opens no code span.
        '\\` <img src=x onerror="alert(1)"> `',
        # A tag longer than any window is still read whole.
        "<img src=x " + " " * 20_000 + 'onerror="alert(1)">',
    ],
)
def test_tags_kramdown_renders_are_judged_where_they_start(markdown: str) -> None:
    import re

    from scholar_lens.domain.markdown.lint import escape_active_html, publish_body

    out = publish_body(f"## A\n\n{markdown}\n", warn=False)
    tags = re.findall(r"<[A-Za-z][^<>]*>", out)
    assert all(escape_active_html(t) == t for t in tags)
    assert (
        "onerror=" not in out.replace("&lt;", "").split("&gt;")[0] or "&lt;img" in out
    )


@pytest.mark.parametrize(
    "prose",
    [
        "[^1]: Source: Vaswani et al.",
        "[^1]: 출처: 논문 3절",
        "The output of [Step 2]: note: see below.",
        "| [x]: y:z |",
    ],
)
def test_prose_with_a_colon_after_brackets_is_kept(prose: str) -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    assert prose in publish_body(f"## A\n\n{prose}\n", warn=False)


@pytest.mark.parametrize(
    "markdown, gone",
    [
        ("[x][a]\n\n[a]:\tjava\tscript:alert(1)", "script:alert"),
        ('[x][a]\n\n[a]: java script:alert(1) "t"', "script:alert"),
        ('<iframe src="data:text/html,<b>x</b>"></iframe>', "<iframe"),
        ('[x](https://a.com){: href="javascript:alert(1)"}', "{: href="),
    ],
)
def test_split_and_non_image_targets_are_inert(markdown: str, gone: str) -> None:
    import re

    from scholar_lens.domain.markdown.lint import publish_body

    out = publish_body(f"## A\n\n{markdown}\n", warn=False)
    if gone.startswith("{:"):
        assert not re.search(r"(?<!\\)\{:[^}]*=", out)
    else:
        assert gone not in out


def test_an_autolink_with_an_on_segment_stays_a_link() -> None:
    from scholar_lens.domain.markdown.lint import escape_active_html

    link = "* <https://docs.vllm.ai/en/latest/serving/online_serving>"
    assert escape_active_html(link) == link
    assert "&lt;" in escape_active_html("<javascript://x/onload>")
    assert "&lt;" in escape_active_html("<svg/onload=alert(1)//@x>")


def test_a_bold_first_term_stays_in_the_summary_lead() -> None:
    from scholar_lens.domain.post_format import summary_lead

    lead = summary_lead(
        "> **LoRA**는 사전학습 가중치를 고정합니다.\n\n## 문제\n\n본문."
    )
    assert "LoRA" in lead
    assert "요약" not in summary_lead(
        "> **요약:** LoRA는 가중치를 고정합니다.\n\n## 문제"
    )


def test_a_quoted_fence_with_liquid_is_wrapped_once() -> None:
    from scholar_lens.domain.markdown.lint import publish_body

    src = "> ```text\n> 질문: {{ question }}\n> ```\n"
    once = publish_body(src)
    assert once.count("{% raw %}") == 1 and publish_body(once) == once


def test_use_math_follows_the_final_body() -> None:
    from scholar_lens.domain.post_format import with_use_math

    front = '---\ntitle: "T"\nuse_math: true\n---\n'
    assert "use_math" not in with_use_math(front + "본문만 있습니다.\n")
    assert "use_math: true" in with_use_math(
        '---\ntitle: "T"\n---\n' + "식 $$x$$입니다.\n"
    )


def test_a_titles_dollar_is_text_in_a_link() -> None:
    from scholar_lens.domain.markdown.links import md_link_text

    assert "$" not in md_link_text("$\\pi_0$: A Flow Model")


def test_a_tag_in_a_subtitle_keeps_its_name_not_its_brackets() -> None:
    from scholar_lens.domain.post_format import _subtitle

    assert (
        _subtitle("<think> 토큰으로 생각하기", None, "Thinking")
        == "think 토큰으로 생각하기"
    )


def test_a_figure_readings_label_never_becomes_alt_text() -> None:
    from scholar_lens.domain.markdown.lint import figure_markers_to_images

    marker = '[Image: alt="image", src="7.png", caption="(Figure analysis, approximate: A bar chart of loss. More.)"]'
    assert figure_markers_to_images(marker).strip() == "![A bar chart of loss.](7.png)"


def test_a_tag_in_a_papers_title_keeps_its_name_in_the_front_matter() -> None:
    from datetime import datetime

    from scholar_lens.domain.paper.models import Attributes, Content, Paper
    from scholar_lens.domain.post_format import PostMeta, paper_front_matter

    paper = Paper(
        arxiv_id="1",
        title="Thinking with <think> Tokens",
        published=datetime(2025, 1, 1),
        pdf_url="https://arxiv.org/pdf/1",
        content=Content(text="x"),
        attributes=Attributes(affiliation="Lab", category="Language-Models"),
    )
    front = paper_front_matter(
        paper, "Paper Reviews", PostMeta(topic=None, tags=[], cover="/c.jpg")
    )
    assert "<think>" not in front and "Thinking with think Tokens" in front


def test_publish_body_straightens_curly_string_quotes_in_code() -> None:
    # PDF-copied code: no language reads ’…’ as a string.
    body = "Text.\n\n```python\nprint(’Best score:’, s)\nf(target=’t5-large’)\n# the user’s default\n```\n"
    out = publish_body(body, warn=False)
    assert "print('Best score:', s)" in out
    assert "f(target='t5-large')" in out
    assert "# the user’s default" in out  # a comment's apostrophe stays
    assert (
        publish_body("인용(“예시”)입니다.\n", warn=False) == "인용(“예시”)입니다.\n"
    )  # prose


def test_publish_body_backticks_a_pdfs_quoted_name_in_code() -> None:
    # LaTeX renders ` as ‘, so a PDF's `Retrieve` reaches a comment as ‘Retrieve‘.
    body = (
        "Text ‘x‘ stays.\n\n```python\n"
        "# ‘Retrieve‘ will use the user’s default\n"
        "# We set ‘teacher=compiled_rag‘ to compose.\n```\n"
    )
    out = publish_body(body, warn=False)
    assert "# `Retrieve` will use the user’s default" in out
    assert "# We set `teacher=compiled_rag` to compose." in out
    assert "Text ‘x‘ stays." in out  # prose is left alone
    code = publish_body("```python\nprint ‘x‘\n```\n", warn=False)
    assert "print ‘x‘" in code  # outside a comment it is not a name


def test_the_prose_patterns_are_the_conventions() -> None:
    # The blog's lint compiles the same strings from post_conventions.yml.
    import yaml

    from scholar_lens.domain.markdown.lint import SENTENCE_COLON, TRANSLATIONESE
    from tests.unit.conventions import BUNDLED

    prose = yaml.safe_load(BUNDLED.read_text(encoding="utf-8"))["prose"]
    assert TRANSLATIONESE.pattern == prose["translationese"]
    assert SENTENCE_COLON.pattern == prose["sentence_colon"]


@pytest.mark.usefixtures("_capture_app_logs")
class TestSingleDollarWarning:
    @pytest.mark.parametrize(
        ("text", "warned"),
        [
            ("복잡도는 $O(n)$ 입니다.", True),
            ("함수 $f(x)$ 를 봅니다.", True),
            ("행렬 $Q, K, V$ 를 곱합니다.", True),
            ("가격은 $5 이고 큰 쪽은 $1.2M 입니다.", False),
            ("시간당 $5 per hour, or $8 at peak.", False),
        ],
    )
    def test_a_letter_led_span_warns_and_a_price_does_not(
        self, caplog, text: str, warned: bool
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="scholar_lens"):
            lint_markdown(text)
        hits = [r for r in caplog.records if "single-$ math" in r.message]
        assert bool(hits) is warned


@pytest.mark.parametrize(
    ("line", "delimiter"),
    [
        ("| --- | :-: |", True),
        ("|:--|--:|", True),
        ("--- | ---", True),
        ("|-|", True),
        ("> | --- |", False),  # a quoted row: callers strip the quote first
        ("---", False),  # a thematic break
        ("| a | b |", False),
        ("- item", False),
    ],
)
def test_one_table_delimiter_rule(line: str, delimiter: bool) -> None:
    from scholar_lens.domain.markdown.tables import TABLE_DELIMITER

    assert bool(TABLE_DELIMITER.match(line)) is delimiter
