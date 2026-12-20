r"""Normalize LaTeX math to the blog's one delimiter: ``$$ ... $$``.

The target Jekyll blog (kramdown GFM + MathJax) renders ``$$...$$`` both inline
and as display math, and nothing else: ``\( ... \)`` and ``\[ ... \]`` come out
as literal "(x_i)", and a ``$$`` block glued to its neighbouring lines renders
inline. kramdown passes math spans through untouched, so underscores inside
``$$`` must NOT be escaped (``\_`` would show as a literal underscore) except
inside ``\text{}``/``\texttt{}``, where they are text.

:func:`normalize_math` rewrites, outside code only:

* ``\( ... \)`` / ``\\( ... \\)`` → inline ``$$ ... $$``;
* ``\[ ... \]`` / ``\\[ ... \\]`` → a display ``$$ ... $$`` block;
* ``\_`` inside ``$$`` → ``_`` (kept within ``\text{}``/``\texttt{}``);
* a ``$$`` span that fills whole lines → surrounded by blank lines (an
  indented one is kept in its list item or dedented outside a list);
* ``\|`` as a conditional bar in a probability/policy call → ``\mid``;
  ``\|`` on a table row → ``\Vert``; a bare ``|`` in inline math →
  ``\vert`` (kramdown would split the line into table cells).

Single ``$`` is prose (currency) and is left alone. The function is idempotent.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass

from scholar_lens.domain.markdown.tables import TABLE_DELIMITER

# Markdown syntax shared by every module (one definition each).
# Hangul as the blog lint's \p{Hangul}: syllables, compatibility and
# conjoining jamo (NFD text), circled and halfwidth forms.
HANGUL = re.compile(
    "[\u1100-\u11ff\u302e\u302f\u3131-\u318e\u3200-\u321e\u3260-\u327e"
    "\ua960-\ua97c\uac00-\ud7a3\ud7b0-\ud7fb\uffa0-\uffdc]"
)
# An image: group 1 alt, group 2 source (balanced parentheses allowed), group 3
# an optional title with its leading space.
IMAGE = re.compile(
    r'!\[([^\]]*)\]\(([^()\s]*(?:\([^()]*\)[^()\s]*)*)((?:\s+"[^"]*")?)\)'
)
# A display equation: "$$" alone on a line … "$$", or one whole-line "$$…$$"
# (a prose line that merely starts with inline math is not one).
DISPLAY_MATH = re.compile(
    r"^[ \t]*\$\$[ \t]*\n.*?\n[ \t]*\$\$[ \t]*$"
    r"|^[ \t]*\$\$(?:(?!\$\$)[^\n])+\$\$[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def image_sources(markdown: str) -> list[str]:
    return [m.group(2) for m in IMAGE.finditer(markdown)]


# A fence line: 3+ backticks or tildes. Any indentation counts (a fence nested
# in a list item is indented past CommonMark's three spaces), and so does a
# blockquote prefix (a fence inside a quote).
_FENCE_LINE = re.compile(r"^[ \t]*(?:>[ \t]?)*[ \t]*(`{3,}|~{3,})(.*)$")


_LIST_MARKER = re.compile(r"^[ \t]*(?:[-*+]|\d+[.)])[ \t]+")
# One whole-line display: a single ``$$…$$`` span (not a line that starts and
# ends with two inline spans), a lone ``$$`` delimiter, or a bracket display.
_WHOLE_LINE_DISPLAY = re.compile(
    r"^[ \t]*(?:\$\$(?:(?!\$\$).)+\$\$|\$\$|\\{1,2}\[.*|.*\\{1,2}\])[ \t]*$"
)


# A whole display on one line: one ``$$…$$`` span or ``\[…\]``.
_ONE_LINE_DISPLAY = re.compile(
    r"^[ \t]*(?:\$\$(?:(?!\$\$).)+\$\$|\\{1,2}\[.*\\{1,2}\])[ \t]*$"
)


def indented_code_lines(lines: list[str]) -> set[int]:
    """Indices of lines kramdown reads as an indented code block: four or more
    columns past the enclosing list item's content (or the margin), after a
    blank line. A whole-line ``$$`` display that opens such a block is left
    out: an over-indented equation is meant as math, and the normalizer
    re-indents it."""
    return set(indented_code_bases(lines))


def indented_code_bases(lines: list[str]) -> dict[int, int]:
    """:func:`indented_code_lines` with each line's base column: the content
    column of its list item (0 at the margin); the code starts 4 past it."""
    code: dict[int, int] = {}
    base = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        width = len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())
        item = _LIST_MARKER.match(line)
        if item and width < base + 4:
            base = len(item.group(0).expandtabs(4))
            continue
        if width == 0:
            base = 0
            continue
        previous_blank = i > 0 and not lines[i - 1].strip()
        if (
            width >= base + 4
            and (previous_blank or i - 1 in code)
            # an over-indented equation opening a block is meant as math; one
            # inside a code block is part of the sample
            and not (previous_blank and _WHOLE_LINE_DISPLAY.match(line))
        ):
            code[i] = base
    return code


def indented_code_test(markdown: str) -> Callable[[int], bool]:
    """A test for "offset sits on a line of an indented code block"."""
    code = indented_code_lines(markdown.split("\n"))
    if not code:
        return lambda _: False
    starts = [0] + [i + 1 for i, ch in enumerate(markdown) if ch == "\n"]
    return lambda offset: bisect_right(starts, offset) - 1 in code


def fence_roles(lines: list[str]) -> list[str]:
    """Each line's role: ``"open"``, ``"code"``, ``"close"`` or ``"prose"``.

    CommonMark rules: a fence closes only on a line of the same character, at
    least as long as the opener, with nothing after it; a backtick opener's
    info string may not contain a backtick; an unclosed fence runs to the end.
    """
    roles: list[str] = []
    opener = ""
    for line in lines:
        match = _FENCE_LINE.match(line.rstrip("\n"))
        if opener:
            run = match.group(1) if match else ""
            if (
                match
                and run[0] == opener[0]
                and len(run) >= len(opener)
                and not match.group(2).strip()
            ):
                roles.append("close")
                opener = ""
            else:
                roles.append("code")
        elif match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
            roles.append("open")
            opener = match.group(1)
        else:
            roles.append("prose")
    return roles


# A fence opener a writer glued to the end of a prose line ("... 같습니다.
# ```python"): the text, then the opening run and its language word.
_GLUED_OPENER = re.compile(
    r"^(?P<text>(?!\s*(?:`{3}|~{3})).*[^`\s])[ \t]+(?P<fence>`{3,}[A-Za-z0-9_+.#-]*)[ \t]*$"
)
_BARE_FENCE = re.compile(r"^\s*`{3,}\s*$")
_INFO_FENCE = re.compile(r"^\s*(?:`{3,}|~{3,})\s*\S")
_LIST_ITEM_PREFIX = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def unglue_fences(markdown: str) -> str:
    """``markdown`` with each code fence opener glued to the end of a prose
    line moved to its own line. Only an opener whose block the text then
    closes is moved: the next fence line is a bare fence that, as written,
    opens a block instead of closing this one (so the code shows as prose
    and its comments as headings)."""
    lines = markdown.split("\n")
    changed = True
    while changed:
        changed = False
        roles = fence_roles(lines)
        for i, (line, role) in enumerate(zip(lines, roles, strict=True)):
            if role != "prose" or not (m := _GLUED_OPENER.match(line)):
                continue
            if m.group("text").count("`") % 2:
                continue  # inside an inline code span
            nxt = next(
                (j for j in range(i + 1, len(lines)) if roles[j] in ("open", "close")),
                None,
            )
            if nxt is None or roles[nxt] != "open" or not _BARE_FENCE.match(lines[nxt]):
                continue
            # In a list item the block stays in the item: the fence takes the
            # item's content column.
            item = _LIST_ITEM_PREFIX.match(line)
            indent = " " * len(item.group(0)) if item else ""
            moved = [
                *lines[:i],
                m.group("text").rstrip(),
                "",
                indent + m.group("fence"),
                *lines[i + 1 :],
            ]
            # Only a move that leaves every fence closed and keeps every
            # opener with a language word an opener: one that turns such an
            # opener into code re-pairs the rest of the text, which is not the
            # writer's slip. (Later blocks the slip swallowed become openers
            # again: that is the repair.)
            if open_fence_line(moved) is not None:
                continue
            after = fence_roles(moved)
            if any(
                roles[j] == "open" and after[j + (2 if j > i else 0)] != "open"
                for j in range(len(lines))
                if j != i and _INFO_FENCE.match(lines[j])
            ):
                continue
            lines = moved
            changed = True
            break
    return "\n".join(lines)


_INFO_WORD = re.compile(r"[\w+#-]*")


def fenced_blocks(markdown: str) -> list[tuple[str, str]]:
    """Each fenced code block as :func:`fence_roles` pairs the fences (at
    any indentation, in a quote too; an unclosed one runs to the end): its
    info word ("python" of "```python title=x") and its body, the quote
    marks of a quoted block left out."""
    lines = markdown.split("\n")
    blocks: list[tuple[str, str]] = []
    info, quoted = "", False
    body: list[str] | None = None
    for line, role in zip(lines, fence_roles(lines), strict=True):
        if role == "open":
            rest = _FENCE_LINE.match(line).group(2)  # type: ignore[union-attr]
            info = _INFO_WORD.match(rest.strip()).group(0)  # type: ignore[union-attr]
            body, quoted = [], bool(QUOTE_PREFIX.match(line))
        elif role == "code" and body is not None:
            body.append(QUOTE_PREFIX.sub("", line) if quoted else line)
        elif role == "close" and body is not None:
            blocks.append((info, "\n".join(body)))
            body = None
    if body is not None:
        blocks.append((info, "\n".join(body)))
    return blocks


def open_fence_line(lines: list[str]) -> int | None:
    """Index of the opener of a fence left unclosed at the end, if any."""
    opened: int | None = None
    for i, role in enumerate(fence_roles(lines)):
        if role == "open":
            opened = i
        elif role == "close":
            opened = None
    return opened


def open_fence(markdown: str) -> str:
    """The opening run of a fence left unclosed at the end ("" when none)."""
    lines = markdown.splitlines()
    opened = open_fence_line(lines)
    if opened is None:
        return ""
    return _FENCE_LINE.match(lines[opened]).group(1)  # type: ignore[union-attr]


def fence_spans(markdown: str) -> list[tuple[int, int]]:
    """``(start, end)`` offsets of every fenced code block, fence lines
    included (an unclosed fence runs to the end of the text)."""
    spans: list[tuple[int, int]] = []
    lines = markdown.splitlines(keepends=True)
    pos, start = 0, -1
    for line, role in zip(lines, fence_roles(lines), strict=True):
        if role == "open":
            start = pos
        pos += len(line)
        if role == "close":
            spans.append((start, pos - (1 if line.endswith("\n") else 0)))
            start = -1
    if start >= 0:
        spans.append((start, len(markdown)))
    return spans


def without_fences(markdown: str) -> str:
    """``markdown`` with every fenced code block replaced by a space."""
    out, pos = [], 0
    for start, end in fence_spans(markdown):
        out.append(markdown[pos:start])
        pos = end
    out.append(markdown[pos:])
    return " ".join(out)


# Inline code first (never rewritten), then the math spans. ``display`` is any
# ``$$...$$`` span, inline or block. Single ``$`` is deliberately not matched.
# Fenced code is found by :func:`fence_spans` (a regex cannot pair fences).
_SPANS = re.compile(
    r"""
    (?P<icode>(?<![`\\])(?P<ib>`+)[^\n]*?(?<!`)(?P=ib)(?!`))
    | (?P<display>\$\$.+?\$\$)
    | (?P<paren>\\{1,2}\((?:\\.|[^\n\\])+?\\{1,2}\))
    | (?P<bracket>^[ \t]*(?:>[ \t]?)*[ \t]*\\{1,2}\[.+?\\{1,2}\][ \t]*$)
    """,
    re.VERBOSE | re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class Segment:
    """A protected or math span: kind is ``fence``, ``icode``, ``display``,
    ``paren`` or ``bracket``."""

    kind: str
    start: int
    end: int


def segments(markdown: str) -> list[Segment]:
    """Code and math spans of ``markdown`` in order (math never inside code)."""
    out: list[Segment] = []
    pos = 0
    for start, end in [*fence_spans(markdown), (len(markdown), len(markdown))]:
        gap = markdown[:start]
        for m in _SPANS.finditer(gap, pos):
            out.append(Segment(m.lastgroup or "", m.start(), m.end()))
        if end > start:
            out.append(Segment("fence", start, end))
        pos = end
    return out


# Single-$ inline math: a $...$ not part of a $$ span. It does not render on
# the blog, but a writer's \mathcal{F}[f](\omega) in it is still math, not a
# link. One that starts with a digit and has no LaTeX is currency ("$5 … $10").
SINGLE_DOLLAR = re.compile(r"(?<![\\$])\$(?!\$)(?!\s)[^$\n]+?(?<!\\)\$(?!\$)")
LATEX_LIKE = re.compile(r"[\\^_{]")
# A formula between single `$`s, as the blog's lint reads one
# (lint-posts.rb SINGLE_DOLLAR_MATH; ASCII \w as in Ruby): `$a*b*c$` renders
# as `$a<em>b</em>c$`. A price starts with a digit, and two prices on a line
# leave a space before the second `$`, so neither reads as one.
BLOG_SINGLE_DOLLAR_MATH = re.compile(
    r"(?<![$\\\w])\$(?=[^$\s\d])(?:[^$\n]{0,80}?[_^*=\\][^$\n]{0,80}?|[A-Za-z])"
    r"(?<!\s)\$(?![$\w])",
    re.ASCII,
)
# A formula between single `$`s that starts with a digit ("$256 \times d$",
# "$1.6\times$"): the blog's rule leaves it to look like a price, and it shows
# as raw TeX. A TeX command, ^ or _ inside tells it from a price.
DIGIT_DOLLAR_TEX = re.compile(
    # No Hangul, `|` (a table cell) or `$` inside; a TeX command, an escaped
    # symbol (`\%`, `\,`), a brace, ^ or _ marks it as TeX.
    r"(?<![$\\\w])\$(?=\d)[^$\n|\uac00-\ud7a3]{0,80}?"
    r"(?:\\[a-zA-Z]+|\\[^a-zA-Z\s]|[\^_{])[^$\n|\uac00-\ud7a3]{0,80}?"
    r"(?<!\s)\$(?![$\w])",
    re.ASCII,  # \w as in the blog's Ruby lint: Hangul next to `$` is no word
)
# TeX next to a single `$` (lint-posts.rb): math that never opened.
LONE_DOLLAR_TEX = re.compile(r"\}\$(?!\$)|(?<!\$)\$\\[a-zA-Z]")
_CODE_SPAN = re.compile(r"(`+)[^`\n]*?\1")
# What a single-dollar formula is looked for in: text outside inline code, $$
# spans and link destinations.
_KEPT_SPANS = re.compile(r"(`+)[^`\n]*?\1|\$\$.+?\$\$|\]\([^)\s]*\)")
# A Markdown link's destination: "](" up to its ")".
_LINK_DESTINATION = re.compile(r"\]\([a-z][\w+.\-]*://[^)\s]*\)", re.IGNORECASE)


def protected_spans(markdown: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every span a Markdown rewrite must leave as is:
    code (fenced, inline), math of every delimiter :func:`segments` knows
    and single-``$`` spans outside them that are no currency amounts."""
    spans = [(s.start, s.end) for s in segments(markdown)]

    def inside(pos: int) -> bool:
        return any(a <= pos < b for a, b in spans)

    def math_like(span: str) -> bool:
        # A link's destination in the span is no LaTeX: a URL's "_" between
        # two prices must not make the text between them math.
        text = _LINK_DESTINATION.sub("](", span)
        return bool(LATEX_LIKE.search(text)) or not span[1].isdigit()

    spans += [
        (m.start(), m.end())
        for m in SINGLE_DOLLAR.finditer(markdown)
        if math_like(m.group(0)) and not inside(m.start())
    ]
    return sorted(spans)


def inline_math_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of the ``$``-delimited math in ``text``: ``$$…$$``
    spans and single-``$`` spans that are no currency amounts
    (:func:`protected_spans`). Prices ("$86", "$86와 $120") are prose."""
    return [(a, b) for a, b in protected_spans(text) if text.startswith("$", a)]


def stray_math_dollar(text: str) -> bool:
    """Whether ``text`` has a ``$`` outside its code and math spans that is
    no price (a digit follows a price's ``$``) and is not escaped: math that
    opens or closes outside ``text``."""
    inside = in_spans(protected_spans(text))
    return any(
        ch == "$"
        and not inside(i)
        and not text[i + 1 : i + 2].isdigit()
        and not (i and text[i - 1] == "\\")
        for i, ch in enumerate(text)
    )


def in_spans(spans: list[tuple[int, int]]) -> Callable[[int], bool]:
    """Whether an offset falls in one of ``spans`` (sorted, disjoint)."""
    starts = [s for s, _ in spans]

    def test(pos: int) -> bool:
        i = bisect_right(starts, pos) - 1
        return i >= 0 and pos < spans[i][1]

    return test


_TEX_COMMAND = re.compile(r"\\[A-Za-z]")
_PAREN_DELIMS = re.compile(r"^\\{1,2}\(|\\{1,2}\)$")
# Letters only, so "\(s\)" after a word is a suffix, not math.
_WORD_SUFFIX = re.compile(r"[A-Za-z]{1,3}")
_BRACKET_DELIMS = re.compile(r"^[ \t]*\\{1,2}\[|\\{1,2}\][ \t]*$")
QUOTE_PREFIX = re.compile(r"^[ \t]*(?:>[ \t]?)+")
# Text-mode commands whose bodies keep a literal ``\_`` (braces nested up to
# three levels): every \text… command, \mathrm and \operatorname, as the blog
# lint treats them. Shared with the post validator.
_NESTED_BRACES = r"\{(?:[^{}]|\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})*\}"
TEXT_COMMAND = re.compile(r"\\(?:text\w*|mathrm|mathtt|operatorname)" + _NESTED_BRACES)
ESCAPED_UNDERSCORE = re.compile(r"\\_")


def _unescape_underscores(math: str) -> str:
    """``\\_`` → ``_`` inside a math span, except within \\text/\\texttt."""
    out: list[str] = []
    pos = 0
    for m in TEXT_COMMAND.finditer(math):
        out.append(ESCAPED_UNDERSCORE.sub("_", math[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(ESCAPED_UNDERSCORE.sub("_", math[pos:]))
    return "".join(out)


# \| and \Vert are for norms and divergences only. Inside a probability or
# policy call (p, P, q, Pr, \pi) a single \| is a conditional bar, and a
# \lVert x \rVert used as the bound of a sum is a length (blog post fixes,
# PR #86). A sub/superscript is braced, one character or one command.
_BRACED = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"  # two nesting levels
_SUB = rf"(?:'|\s*[_^](?:{_BRACED}|\\[A-Za-z]+|\w|\*))*"
# p, P, q (not Q, the action value; not a subscript as in D_p or \ell_p),
# \mathbb{P}, \Pr (also with brackets) and \pi, bare or decorated (\hat{p},
# \tilde{\pi}) and primed (p'), opened plainly or with \left.
_BASE = r"(?:\\pi|\\Pr|\\mathbb\{P\}|(?<![\\A-Za-z_^])[pPq])"
_CALL = re.compile(
    rf"(?P<head>(?:\\(?:hat|tilde|bar|widehat|widetilde)\{{{_BASE}\}}|{_BASE})"
    # The argument may hold braced groups and one level of parentheses
    # (p(y_{\tau(k)}|x), \pi(y \mid f(x))).
    rf"{_SUB}\s*(?:\\left\s*)?(?P<open>[(\[]))"
    rf"(?P<arg>(?:{_BRACED}|\([^()\[\]]*\)|[^()\[\]{{}}])*)(?P<close>[)\]])"
)
_NORM_BAR = re.compile(r"(?<!\\)\\(?:\||Vert(?![A-Za-z]))")
_LENGTH_BOUND = re.compile(
    r"\\(?:sum|prod)\s*_(?:\{(?:[^{}]|\{[^{}]*\})*\}|\\?\w)\s*"
    r"\^\{\s*(?:\\lVert|\\\|)\s*(?P<x>[^{}\\|]+?|[^{}\\|]*\{[^{}]*\})\s*(?:\\rVert|\\\|)\s*\}"
)


# A bare | in a probability call (not \\|, \\vert or a doubled ||).
_CALL_BARE_BAR = re.compile(r"(?<![\\|])\|(?!\|)")
# Optimization operators models write as macros MathJax does not define
# (\\minimize renders as red raw text): written as starred operator names,
# so limits go under them in display math as with \\min.
_OPERATOR_NAMES = {
    "minimize": "minimize",
    "maximize": "maximize",
    "argmin": "arg\\,min",
    "argmax": "arg\\,max",
}
_OPERATOR_MACRO = re.compile(r"\\(" + "|".join(_OPERATOR_NAMES) + r")(?![A-Za-z])")


def _as_operator(m: re.Match[str]) -> str:
    return f"\\operatorname*{{{_OPERATOR_NAMES[m.group(1)]}}}"


def _fix_bars(math: str) -> str:
    """Conditional bars written as \\| or a bare | inside a probability
    call become \\mid; \\minimize, \\argmin and the like become starred
    operator names; a \\lVert x \\rVert that bounds a sum (a length) becomes
    \\lvert x \\rvert everywhere in the span."""

    def conditional(m: re.Match[str]) -> str:
        arg = m.group("arg")
        bare = list(_CALL_BARE_BAR.finditer(arg))
        if (
            len(bare) == 1
            and not _NORM_BAR.search(arg)
            and {m.group("open"), m.group("close")} in ({"(", ")"}, {"[", "]"})
        ):
            # p(y|x): a bare | in the call is the conditional bar too.
            rest = arg[bare[0].end() :]
            sep = " " if rest[:1].isalpha() else ""
            return (
                f"{m.group('head')}{arg[: bare[0].start()]}\\mid{sep}{rest}"
                f"{m.group('close')}"
            )
        if len(_NORM_BAR.findall(arg)) != 1 or {
            m.group("open"),
            m.group("close"),
        } not in (
            {"(", ")"},
            {"[", "]"},
        ):
            return m.group(0)
        # A letter right after the bar would glue onto the command (\midx).
        bar = _NORM_BAR.search(arg)
        if bar is None:
            return m.group(0)
        rest = arg[bar.end() :]
        sep = " " if rest[:1].isalpha() else ""
        return (
            f"{m.group('head')}{arg[: bar.start()]}\\mid{sep}{rest}{m.group('close')}"
        )

    math = _OPERATOR_MACRO.sub(_as_operator, _CALL.sub(conditional, math))
    for x in {m.group("x").strip() for m in _LENGTH_BOUND.finditer(math)}:
        # The same quantity elsewhere in the span, unless subscripted like a
        # norm (\|x\|_2).
        norm = re.compile(
            rf"(?:\\lVert|\\\|)\s*{re.escape(x)}\s*(?:\\rVert|\\\|)(?!\s*[_^])"
        )
        math = norm.sub(lambda _, x=x: f"\\lvert {x} \\rvert", math)
    return math


def _as_display(
    body: str, indent: str = "", quote: str = "", attr_follows: bool = False
) -> str:
    """A display block; ``indent`` keeps it inside a list item, ``quote``
    (blockquote markers) inside a quote. A kramdown attribute line right
    after it (``attr_follows``) stays glued to it."""
    lines = [QUOTE_PREFIX.sub("", line).strip() for line in body.strip().splitlines()]
    lines = [line for line in lines if line] or [""]
    if quote:
        bar = quote.rstrip()
        tail = "" if attr_follows else f"\n{bar}"
        return f"{bar}\n{quote}$$" + f"\n{quote}".join(lines) + "$$" + tail
    tail = "" if attr_follows else "\n\n"
    return f"\n\n{indent}$$" + f"\n{indent}".join(lines) + "$$" + tail


_ATTR_LINE = re.compile(r"\n[ \t]*(?:>[ \t]?)*[ \t]*\{:")


def _attr_follows(markdown: str, end: int) -> bool:
    """Whether the next line is a kramdown attribute list (``{: .class}``)."""
    return _ATTR_LINE.match(markdown, end) is not None


# kramdown splits table cells at \| even inside math (a norm turns into an
# absolute value), so on a table row it is written \Vert.
_TABLE_NORM_BAR = re.compile(r"(?<!\\)\\\|(?P<next>[A-Za-z]?)")


def _as_vert(m: re.Match[str]) -> str:
    return "\\Vert" + (" " + m.group("next") if m.group("next") else "")


def _on_table_row(markdown: str, start: int) -> bool:
    """Whether ``start`` is on a table row: one that starts with ``|``, or a
    pipe-less row of a table whose delimiter row (``--- | ---``) is in the
    same block of lines."""
    line_start = markdown.rfind("\n", 0, start) + 1
    before = QUOTE_PREFIX.sub("", markdown[line_start:start])
    if before.lstrip().startswith("|"):
        return True
    line_end = markdown.find("\n", start)
    if "|" not in markdown[line_start : len(markdown) if line_end == -1 else line_end]:
        return False  # a pipe-less table row still has its cell separators
    block_start = markdown.rfind("\n\n", 0, line_start)
    block_start = 0 if block_start == -1 else block_start + 2
    block_end = markdown.find("\n\n", start)
    block_end = len(markdown) if block_end == -1 else block_end
    return any(
        TABLE_DELIMITER.match(QUOTE_PREFIX.sub("", line))
        for line in markdown[block_start:block_end].split("\n")
    )


def _columns(indent: str) -> int:
    return len(indent.expandtabs(4))


def indent_width(line: str) -> int:
    return _columns(line[: len(line) - len(line.lstrip(" \t"))])


def _list_indent(markdown: str, start: int, text: str) -> str:
    """The indent for an indented display: the content column of the list
    item it continues (so it stays in the item without turning into an
    indented code block), or none outside a list (an indent of four or more
    there would make it code). A display glued to its item (no blank line
    between) goes to the item's column even when it is indented less: at its
    own indent it would end the item and restart the list."""
    indent = text[: len(text) - len(text.lstrip(" \t"))]
    if not indent:
        return ""
    width = _columns(indent)
    line_start = markdown.rfind("\n", 0, start) + 1
    glued = True
    for line in _lines_before(markdown, line_start):
        if not line.strip():
            glued = False
            continue
        item = _LIST_MARKER.match(line)
        if item:
            column = _columns(item.group(0))
            return " " * column if width >= column or glued else indent
        if indent_width(line) == 0:
            return ""  # a paragraph at the margin: not in a list
    return ""


def _lines_before(markdown: str, end: int) -> list[str]:
    """Up to ``_MAX_SCAN`` lines ending at offset ``end``, nearest first (a
    bounded walk back, so long documents stay linear)."""
    out: list[str] = []
    stop = end
    while stop > 0 and len(out) < _MAX_SCAN:
        begin = markdown.rfind("\n", 0, stop - 1) + 1
        out.append(
            markdown[begin : stop - 1]
            if markdown[stop - 1] == "\n"
            else markdown[begin:stop]
        )
        stop = begin
    return out


def _reindent(text: str, indent: str) -> str:
    """Every line of a display at ``indent`` (its own indent replaced)."""
    return "\n".join(indent + line.lstrip(" \t") for line in text.split("\n"))


def _fills_lines(markdown: str, start: int, end: int) -> bool:
    """Whether a span occupies its lines alone (blockquote markers aside)."""
    line_start = markdown.rfind("\n", 0, start) + 1
    line_end = markdown.find("\n", end)
    line_end = len(markdown) if line_end == -1 else line_end
    before = QUOTE_PREFIX.sub("", markdown[line_start:start])
    return not (before + markdown[end:line_end]).strip()


# A "$$ … $$" pair kramdown cannot read as one formula: it crosses a blank
# line or a table's delimiter row (a stray $$ paired with the next real one).
# Its text is prose, not math, so no math rewrite may touch it; the validator
# reports the unpaired $$. (A wrapped formula whose next line starts with | is
# still one formula.)
_UNREADABLE_SPAN = re.compile(r"\n[ \t>]*\n|\n[ \t>]*\|?[ \t]*:?-{3,}[ \t]*[|:]")
# A wrapped span is two blocks to kramdown when a later line starts a heading,
# or a sibling list item of the item it opened in (a stray $$ in "- A: $$2/h"
# paired with the next item's), or when it starts on a table row (rows never
# wrap). A formula wrapped in a paragraph ("$$a\n+ b$$") is still joined.
_NEW_HEADING_LINE = re.compile(r"\n[ \t]*(?:>[ \t]?)*[ \t]*#{1,6}[ \t]")
_NEW_ITEM_LINE = re.compile(r"\n[ \t]*(?:>[ \t]?)*[ \t]*(?:[-*+]|\d+[.)])[ \t]")


def _unreadable(markdown: str, start: int, end: int) -> bool:
    """Whether ``markdown[start:end]`` ("$$ … $$") is not one formula to
    kramdown (see :data:`_UNREADABLE_SPAN`)."""
    text = markdown[start:end]
    if _UNREADABLE_SPAN.search(text):
        return True
    if "\n" not in text:
        return False
    line_start = markdown.rfind("\n", 0, start) + 1
    lead = QUOTE_PREFIX.sub("", markdown[line_start:start]).lstrip()
    if lead.startswith("|") or _NEW_HEADING_LINE.search(text):
        return True
    in_item = _LIST_MARKER.match(lead) is not None
    return in_item and _NEW_ITEM_LINE.search(text) is not None


_BLOCK_OPEN = re.compile(r"[ \t]*(?:>[ \t]?)*[ \t]*(?:\$\$|\\{1,2}\[)[ \t]*\n")
_BLOCK_CLOSE = re.compile(r"\n[ \t]*(?:>[ \t]?)*[ \t]*(?:\$\$|\\{1,2}\])[ \t]*$")


def _is_block_display(markdown: str, start: int, end: int) -> bool:
    """A display on its own lines ("$$\n … \n$$", or the same with \\[ \\]):
    kramdown reads a $$ block as one formula even across blank lines, and a
    bracket block becomes one."""
    text = markdown[start:end]
    return (
        _fills_lines(markdown, start, end)
        and _BLOCK_OPEN.match(text) is not None
        and _BLOCK_CLOSE.search(text) is not None
    )


def _opens_item(markdown: str, start: int, end: int) -> bool:
    """A ``$$`` span that fills the first line of a list item ("1. $$x$$", or
    a block "1. $$" … "$$"): kramdown renders it as the item's display, so
    it is neither joined into one line nor run into the text after it."""
    line_start = markdown.rfind("\n", 0, start) + 1
    line_end = markdown.find("\n", end)
    line_end = len(markdown) if line_end == -1 else line_end
    if _LIST_MARKER.fullmatch(markdown[line_start:start]) is None:
        return False
    return not markdown[end:line_end].strip()


def _rewrite_spans(markdown: str) -> str:
    out: list[str] = []
    pos = 0
    in_code = indented_code_test(markdown)
    for seg in segments(markdown):
        text = markdown[seg.start : seg.end]
        if (
            seg.kind in ("display", "bracket")
            and _unreadable(markdown, seg.start, seg.end)
            and not _is_block_display(markdown, seg.start, seg.end)
        ):
            continue
        if seg.kind != "fence" and in_code(seg.start):
            continue  # code, not math
        if seg.kind == "paren":
            body = _PAREN_DELIMS.sub("", text)
            if HANGUL.search(body) and not _TEX_COMMAND.search(body):
                continue  # Markdown-escaped parentheses around prose: "\(약 3달러\)"
            if (
                _WORD_SUFFIX.fullmatch(body)
                and markdown[seg.start - 1 : seg.start].isalpha()
            ):
                continue  # a plural glued to its word: "model\(s\)"
            text = "$$" + _fix_bars(_unescape_underscores(body)).strip() + "$$"
        elif seg.kind == "bracket":
            quote_match = QUOTE_PREFIX.match(text)
            quote = quote_match.group(0) if quote_match else ""
            if quote:
                # The indent before ">" keeps a quote inside its list item.
                lead = quote[: len(quote) - len(quote.lstrip())]
                lead = _list_indent(markdown, seg.start, lead + ">")
                quote = lead + quote.strip() + " "
                text = text[quote_match.end() :]  # type: ignore[union-attr]
            indent = "" if quote else _list_indent(markdown, seg.start, text)
            body = _BRACKET_DELIMS.sub("", text.strip())
            text = _as_display(
                _fix_bars(_unescape_underscores(body)),
                indent,
                quote,
                attr_follows=_attr_follows(markdown, seg.end),
            )
        elif seg.kind == "display":
            text = _fix_bars(_unescape_underscores(text))
            item_block = _opens_item(markdown, seg.start, seg.end)
            following = markdown[seg.end + 1 :].split("\n", 1)[0]
            if item_block and following.strip() and not _LIST_MARKER.match(following):
                text += "\n"  # a display opening an item, then a paragraph in it
            if (
                "\n" in text
                and not item_block
                and not _fills_lines(markdown, seg.start, seg.end)
                and not _BARE_BAR.search(_vert_bars(text[2:-2]))
            ):
                # An inline span wrapped over lines: one line (same render, and
                # the blog lint checks math line by line). Not with a | that
                # stays (in \text{}): on one line it would split into a table.
                text = re.sub(r"[ \t]*\n[ \t]*(?:>[ \t]?)*[ \t]*", " ", text)
            line_start = markdown.rfind("\n", 0, seg.start) + 1
            lead = markdown[line_start : seg.start]
            if lead and not lead.strip() and _fills_lines(markdown, seg.start, seg.end):
                # An indented whole-line display: in its list item, or dedented.
                indent = _list_indent(markdown, seg.start, lead + text)
                if indent != lead:
                    out.append(markdown[pos:line_start])
                    out.append(_reindent(text, indent))
                    pos = seg.end
                    continue
        if seg.kind in ("paren", "display") and _on_table_row(markdown, seg.start):
            text = _TABLE_NORM_BAR.sub(_as_vert, text)
        out.append(markdown[pos : seg.start])
        out.append(text)
        pos = seg.end
    out.append(markdown[pos:])
    return "".join(out)


def _is_table_or_list_line(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("|") or bool(re.match(r"([-*+]|\d+\.)\s", stripped))


def _isolate_display_blocks(markdown: str) -> str:
    """Put blank lines around ``$$`` spans that occupy whole lines, so kramdown
    renders them as display math; table rows and list items are left alone."""
    out: list[str] = []
    pos = 0
    for seg in segments(markdown):
        if seg.kind != "display":
            continue
        start, end = seg.start, seg.end
        line_start = markdown.rfind("\n", 0, start) + 1
        line_end = markdown.find("\n", end)
        line_end = len(markdown) if line_end == -1 else line_end
        before, after = markdown[line_start:start], markdown[end:line_end]
        if before.strip() or after.strip():
            continue  # inline math inside a sentence
        if before or _is_table_or_list_line(markdown[line_start:line_end]):
            continue  # indented (list continuation) or table row
        prefix = markdown[pos:line_start]
        out.append(prefix)
        if prefix and not prefix.endswith("\n\n"):
            out.append("\n")
        out.append(markdown[line_start:end])
        rest = markdown[end:]
        # A kramdown attribute list ("{: .class}") stays glued to its block.
        if rest and not rest.startswith("\n\n") and not _attr_follows(markdown, end):
            out.append("\n" if rest.startswith("\n") else "\n\n")
        pos = end
    out.append(markdown[pos:])
    return "".join(out)


# kramdown reads a bare | in inline math as a table-cell separator: a
# one-line paragraph holding $$|S|$$ or $$p(y|x)$$ becomes a table. \vert is
# the same symbol in TeX (also after \left/\right/\big and in \{x | …\}), so
# inline spans spell it that way. Not inside text-mode commands or an array
# column spec, where | is not the delimiter; the validator still reports
# those.
_BARE_BAR = re.compile(r"(?<!\\)\|(?P<next>[A-Za-z]?)")
_BAR_KEEP = re.compile(
    r"\\(?:text\w*|mbox|mathrm|operatorname)\s*"  # also "\text {…}", \mbox
    + _NESTED_BRACES
    + r"|\\begin\{array\}"
    + _NESTED_BRACES
    + r"|\\href\{[^{}]*\}"  # a URL, not math
)


def _as_vert_bar(m: re.Match[str]) -> str:
    return "\\vert" + (" " + m.group("next") if m.group("next") else "")


def _vert_bars(math: str) -> str:
    out: list[str] = []
    pos = 0
    for keep in _BAR_KEEP.finditer(math):
        out.append(_BARE_BAR.sub(_as_vert_bar, math[pos : keep.start()]))
        out.append(keep.group(0))
        pos = keep.end()
    out.append(_BARE_BAR.sub(_as_vert_bar, math[pos:]))
    return "".join(out)


def _is_display_block(markdown: str, start: int, end: int) -> bool:
    """A ``$$`` span kramdown renders as a block: alone on its lines with a
    blank line (or the text's edge) before and after."""
    if not _fills_lines(markdown, start, end):
        return False
    line_start = markdown.rfind("\n", 0, start) + 1
    line_end = markdown.find("\n", end)
    before = (
        markdown[: max(line_start - 1, 0)].rsplit("\n", 1)[-1] if line_start else ""
    )
    after = "" if line_end == -1 else markdown[line_end + 1 :].split("\n", 1)[0]
    return not QUOTE_PREFIX.sub("", before).strip() and not (
        QUOTE_PREFIX.sub("", after).strip()
    )


def _vert_inline_bars(markdown: str) -> str:
    """Bare ``|`` → ``\\vert`` in every ``$$`` span that is not a display block
    (inline, wrapped across lines, in a list item, quote or table row)."""
    out: list[str] = []
    pos = 0
    in_code = indented_code_test(markdown)
    for seg in segments(markdown):
        if seg.kind != "display" or _is_display_block(markdown, seg.start, seg.end):
            continue
        text = markdown[seg.start : seg.end]
        if _unreadable(markdown, seg.start, seg.end) or in_code(seg.start):
            continue
        out.append(markdown[pos : seg.start])
        out.append("$$" + _vert_bars(text[2:-2]) + "$$")
        pos = seg.end
    out.append(markdown[pos:])
    return "".join(out)


def collapse_blank_runs(markdown: str) -> str:
    """Squeeze 3+ newlines (left by display conversion) outside code fences."""
    out: list[str] = []
    pos = 0
    for start, end in fence_spans(markdown):
        out.append(re.sub(r"\n{3,}", "\n\n", markdown[pos:start]))
        out.append(markdown[start:end])
        pos = end
    out.append(re.sub(r"\n{3,}", "\n\n", markdown[pos:]))
    return "".join(out)


def _isolate_nested_displays(markdown: str) -> str:
    """Blank lines around a whole-line ``$$`` display (one line, or a block
    over several) glued to the text of a blockquote (``>`` blank lines) or a
    list item (blank lines; the display keeps the item's content indent), so
    kramdown renders it as display math rather than folding it into the
    paragraph."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    in_code = indented_code_test(markdown)
    blocks: dict[int, int] = {}  # first line -> last line of a whole-line display
    for seg in segments(markdown):
        if (
            seg.kind != "display"
            or not _fills_lines(markdown, seg.start, seg.end)
            or in_code(seg.start)
        ):
            continue
        if _unreadable(markdown, seg.start, seg.end) and not _is_block_display(
            markdown, seg.start, seg.end
        ):
            continue
        blocks[markdown.count("\n", 0, seg.start)] = markdown.count("\n", 0, seg.end)
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        last = blocks.get(i)
        if last is None or roles[i] != "prose":
            out.append(line)
            i += 1
            continue
        block = lines[i : last + 1]
        quote = QUOTE_PREFIX.match(line)
        prefix = quote.group(0) if quote else line[: len(line) - len(line.lstrip())]
        rest = line[len(prefix) :]
        if quote and not all(QUOTE_PREFIX.match(other) for other in block):
            quote = None  # a lazy continuation, not a quoted block
        if not (quote or prefix):
            out.extend(block)
            i = last + 1
            continue
        if not quote:
            # A list continuation: only at the item's own content column.
            column = list_column(lines, i)
            if column is None or len(prefix.expandtabs(4)) != column:
                out.extend(block)
                i = last + 1
                continue
        else:
            # Glued under a list item that goes on inside the quote: at the
            # item's column, so the list does not split around it.
            lo, hi = max(0, i - _MAX_SCAN), min(len(lines), last + 1 + _MAX_SCAN)
            inner = [QUOTE_PREFIX.sub("", other) for other in lines[lo:hi]]
            column = list_column(inner, i - lo)
            goes_on = _LIST_MARKER.match(
                next((t for t in inner[last + 1 - lo :] if t.strip()), "")
            )
            if (
                column
                and goes_on
                and len(rest.expandtabs(4)) - len(rest.lstrip()) < column
            ):
                block = [
                    prefix + " " * column + QUOTE_PREFIX.sub("", b).lstrip()
                    for b in block
                ]
        separator = prefix.rstrip() if quote else ""
        if _has_text(lines, i - 1, bool(quote)):
            out.append(separator)
        out.extend(block)
        if _has_text(lines, last + 1, bool(quote)) and not _ATTR_LINE.match(
            "\n" + lines[last + 1]
        ):
            out.append(separator)
        i = last + 1
    return "\n".join(out)


def _has_text(lines: list[str], j: int, quoted: bool) -> bool:
    """Whether line ``j`` exists and holds text (after quote markers)."""
    if not 0 <= j < len(lines):
        return False
    other = QUOTE_PREFIX.sub("", lines[j]) if quoted else lines[j]
    return bool(other.strip())


def list_column(lines: list[str], i: int) -> int | None:
    """Content column of the list item line ``i`` continues, if any: back
    over its glued lines, and over blank lines when everything after them is
    indented to the item's content (an indented heading or paragraph)."""
    crossed_blank, least = False, None
    for line in reversed(lines[max(0, i - _MAX_SCAN) : i]):
        if not line.strip():
            crossed_blank = True
            continue
        item = _LIST_MARKER.match(line)
        if item:
            column = len(item.group(0).expandtabs(4))
            if crossed_blank and (least is None or least < column):
                return None
            return column
        if not line[:1].isspace():
            return None
        width = indent_width(line)
        least = width if least is None else min(least, width)
    return None


_DISPLAY_START = re.compile(r"^[ \t]*(?:\$\$|\\{1,2}\[)")
_NOT_PROSE_START = ("#", "|", ">")
# A thematic break (***, ---, ___) or a setext underline (===): never part of
# a run moved into a list item.
_RULE_LINE = re.compile(r"^[ \t]*(?:([-*_])(?:[ \t]*\1){2,}|=+)[ \t]*$")
# Lines a glued run or a multi-line display is followed over at most (a
# bound, so a pathological post stays linear).
_MAX_SCAN = 200


def _not_prose(line: str) -> bool:
    return line.lstrip().startswith(_NOT_PROSE_START) or bool(_RULE_LINE.match(line))


def _owning_items(lines: list[str], i: int) -> list[int]:
    """The list item lines that line ``i`` is glued under (no blank line
    between): the nearest first, then the items enclosing it, back over
    indented continuation lines."""
    found: list[int] = []
    least = None
    for j in range(i - 1, max(-1, i - 1 - _MAX_SCAN), -1):
        line = lines[j]
        if not line.strip() or line.lstrip().startswith(">"):
            break
        indent = indent_width(line)
        if _LIST_MARKER.match(line) and (least is None or indent < least):
            found.append(j)
            least = indent
        elif not line[:1].isspace():
            break
        if indent == 0:
            break
    return found


def _opens_display(line: str) -> bool:
    """Whether a line starts a whole-line display: one ``$$…$$`` or ``\\[…\\]``,
    or the first line of one over several (``$$`` alone or with the first
    part of the formula)."""
    stripped = line.strip()
    if stripped.startswith("$$"):
        return bool(_ONE_LINE_DISPLAY.match(line)) or stripped.count("$$") == 1
    return bool(_DISPLAY_START.match(line))


def _list_goes_on(item: str, other: str) -> bool:
    """Whether item line ``other`` continues ``item``'s list (same indent and
    marker kind; kramdown ignores the numbers) or opens a list nested in it."""
    a, b = _LIST_MARKER.match(item), _LIST_MARKER.match(other)
    if not (a and b):
        return False
    if indent_width(other) != indent_width(item):
        return indent_width(other) > indent_width(item)
    first, second = (m.group(0).strip()[0] for m in (a, b))
    return first == second or (first.isdigit() and second.isdigit())


def _display_close(lines: list[str], roles: list[str], i: int) -> int | None:
    """The line that closes the multi-line display opened at line ``i``: the
    first line after it with an odd ``$$`` count (``\\]`` for a bracket
    display), as kramdown pairs them. None when that line has text after the
    closer (an inline span wrapped over lines, ``$$.``), or a blank line or
    code comes first (inner lines may start with ``-`` or ``|``)."""
    bracket = "$$" not in lines[i]
    for k in range(i + 1, min(len(lines), i + 1 + _MAX_SCAN)):
        line = lines[k]
        stripped = line.strip()
        if roles[k] != "prose" or not stripped:
            return None
        closes = "\\]" in stripped if bracket else stripped.count("$$") % 2 == 1
        if closes:
            closer = "\\]" if bracket else "$$"
            return k if stripped.endswith(closer) else None
    return None


def _glued_run(
    lines: list[str], roles: list[str], i: int
) -> list[tuple[int, int]] | None:
    """The run glued under a list item from the display at line ``i`` down to
    the first blank line (blank lines inside a fence or a ``$$`` block do not
    end it) or the next list item: its chunks as ``(first, last)`` line
    ranges, or None when it holds a heading, table or quote."""
    chunks: list[tuple[int, int]] = []
    j = i
    while j < len(lines) and lines[j].strip():
        if j >= i + _MAX_SCAN:
            return None  # an unbounded run: left alone
        line = lines[j]
        if j > i and _LIST_MARKER.match(line):
            break
        if roles[j] == "open":
            k = j
            while (
                k + 1 < len(lines)
                and roles[k] != "close"
                and (k == j or roles[k] == "code")
            ):
                k += 1
            chunks.append((j, k))
            j = k + 1
            continue
        if _not_prose(line):
            return None
        if _opens_display(line) and not _ONE_LINE_DISPLAY.match(line):
            close = _display_close(lines, roles, j)
            if close is None:
                return None  # not a clean whole-line display: left alone
            chunks.append((j, close))
            j = close + 1
            continue
        chunks.append((j, j))
        j += 1
    return chunks


def _item_display_tail(
    lines: list[str], roles: list[str], i: int
) -> tuple[int, int] | None:
    """For a list item whose first line is a whole display (``1. $$x$$``, or
    ``1. $$`` … ``$$``), the glued paragraph lines after it that sit left of
    the item's content column, as ``(first, last)``; None otherwise."""
    marker = _LIST_MARKER.match(lines[i])
    if not marker:
        return None
    rest = lines[i][marker.end() :]
    if _ONE_LINE_DISPLAY.match(rest) and rest.strip().startswith("$$"):
        end = i
    elif rest.strip() == "$$":
        close = _display_close(lines, roles, i)
        if close is None:
            return None
        end = close
    else:
        return None
    column = _columns(marker.group(0))
    first = last = end + 1
    while (
        last < len(lines)
        and lines[last].strip()
        and roles[last] == "prose"
        and indent_width(lines[last]) < column
        and not _LIST_MARKER.match(lines[last])
        and not _not_prose(lines[last])
        and not _opens_display(lines[last])
    ):
        last += 1
    return (first, last - 1) if last > first else None


def _fold_glued_runs(markdown: str) -> str:
    """Keep a display glued under a list item (no blank line between) in the
    item. A whole-line display at the margin, or indented less than the
    item's content, would end the item and split the list (an ordered one
    restarting at 1). So the whole glued run from the display to the first
    blank line (explanations, more displays, fences) moves to the item's
    content column as one unit, with blank lines around its displays and
    fences. It applies when the list goes on after the run, or when the run
    is indented (already inside the item); otherwise the text is left for the
    validator to report."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    # Lines of an indented code block (a list sample inside code) stay as written.
    code = indented_code_lines(lines)
    roles = ["code" if k in code else role for k, role in enumerate(roles)]
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if roles[i] == "prose" and (tail := _item_display_tail(lines, roles, i)):
            # A display that fills an item's first line, then a paragraph at
            # the margin: indent the paragraph into the item, or the list
            # ends there and the next step restarts at 1.
            column = _columns(_LIST_MARKER.match(line).group(0))  # type: ignore[union-attr]
            first, last = tail
            out.extend(lines[i:first])
            out.extend(" " * column + b.lstrip(" \t") for b in lines[first : last + 1])
            i = last + 1
            continue
        items = (
            [j for j in _owning_items(lines, i) if roles[j] == "prose"]
            if roles[i] == "prose" and _opens_display(line)
            else []
        )
        chunks = _glued_run(lines, roles, i) if items else None
        if not chunks:
            out.append(line)
            i += 1
            continue
        end = chunks[-1][1] + 1
        after = next((k for k in range(end, len(lines)) if lines[k].strip()), None)
        # The item whose list goes on after the run (an enclosing one when the
        # display follows a nested list), else the nearest one.
        going = [
            j
            for j in items
            if after is not None and _list_goes_on(lines[j], lines[after])
        ]
        goes_on = bool(going)
        item = going[0] if going else items[0]
        marker = _LIST_MARKER.match(lines[item])
        column = _columns(marker.group(0))  # type: ignore[union-attr]
        width = indent_width(line)
        if width >= column or not (goes_on or width > 0):
            out.append(line)
            i += 1
            continue
        pad = " " * column
        out.append("")
        previous = "block"  # the item's text before the run
        for first, last in chunks:
            block = lines[first : last + 1]
            kind = "text" if first == last and not _opens_display(block[0]) else "block"
            if roles[first] == "open":
                base = len(block[0]) - len(block[0].lstrip(" \t"))
                block = [
                    pad + b[min(base, len(b) - len(b.lstrip(" \t"))) :] for b in block
                ]
            else:
                block = [pad + b.lstrip(" \t") for b in block]
            attribute = block[0].lstrip().startswith("{:")
            if out[-1].strip() and (kind == "block" or previous == "block"):
                if not (attribute and previous == "block"):
                    out.append("")
            out.extend(block)
            previous = kind
        if after is not None and after == end:
            out.append("")
        i = end
    return "\n".join(out)


# kramdown reads only "1." as an ordered item ("1)" is a paragraph).
_ORDERED_MARKER = re.compile(r"^[ \t]*(\d+)\.[ \t]+")


def _fold_spaced_runs(markdown: str) -> str:
    """Keep a display set apart from an ordered item by blank lines in the
    item when the list goes on after it. A display (with any paragraphs
    around it) indented less than the item's content ends the list, and
    kramdown restarts the next item ("4.") at 1. When the next item continues
    the same list and is numbered above 1, the whole run between the two
    items moves to the item's content column. A run holding a heading,
    table, quote, fence or rule, or one with no display, is left as written
    (the validator reports what still splits a list); other lines of the run
    (HTML, footnote or link definitions) move with it."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    code = indented_code_lines(lines)
    out = list(lines)
    item: int | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if roles[i] != "prose" or i in code:
            item = None
            i += 1
            continue
        if _LIST_MARKER.match(line):
            item = i if _ORDERED_MARKER.match(line) else None
            i += 1
            continue
        if item is None or not line.strip():
            i += 1
            continue
        column = _columns(_LIST_MARKER.match(lines[item]).group(0))  # type: ignore[union-attr]
        if indent_width(line) >= column:
            i += 1
            continue
        if lines[i - 1].strip():
            # Glued to the item (a lazy continuation, or _fold_glued_runs's).
            item = None
            i += 1
            continue
        run_end = i
        while run_end < len(lines) and run_end - i < _MAX_SCAN:
            if not lines[run_end].strip():
                run_end += 1
                continue
            if _LIST_MARKER.match(lines[run_end]):
                break
            if (
                roles[run_end] != "prose"
                or run_end in code
                or _not_prose(lines[run_end])
                or lines[run_end].lstrip().startswith("|")
            ):
                run_end = len(lines)  # not a plain run: left alone
                break
            run_end += 1
        if run_end >= len(lines):
            item = None
            i += 1
            continue
        run, after = range(i, run_end), lines[run_end]
        number = _ORDERED_MARKER.match(after)
        if (
            number is not None
            and int(number.group(1)) > 1
            and indent_width(after) == indent_width(lines[item])
            and _list_goes_on(lines[item], after)
            and any(
                _opens_display(lines[k]) and indent_width(lines[k]) < column
                for k in run
            )
        ):
            # Lines already at the item's column (its own continuation) stay.
            pad = " " * column
            for k in run:
                if lines[k].strip() and indent_width(lines[k]) < column:
                    out[k] = pad + lines[k].lstrip(" \t")
        item = None
        # The run's lines hold no item, so the scan resumes at the next one.
        i = run_end
    return "\n".join(out)


_DISPLAY_SPAN = re.compile(r"\$\$(.+?)\$\$", re.S)
# Inline math nested in \text{} inside a display ("\text{bo$n$}"): the lone
# "$" ends the display for the blog's renderer.
_TEXT_WITH_MATH = re.compile(r"\\text\{([^{}$]*)\$([^$]+)\$([^{}$]*)\}")


def _unnest_text_math(markdown: str) -> str:
    """``\\text{bo$n$}`` inside display math as ``\\text{bo}n``, outside code."""
    code = fence_spans(markdown)

    def display(m: re.Match[str]) -> str:
        if any(start <= m.start() < end for start, end in code):
            return m.group(0)
        body = m.group(1)
        while _TEXT_WITH_MATH.search(body):
            body = _TEXT_WITH_MATH.sub(
                lambda t: (f"\\text{{{t.group(1)}}}" if t.group(1) else "")
                + t.group(2)
                + (f"\\text{{{t.group(3)}}}" if t.group(3) else ""),
                body,
            )
        return f"$${body}$$"

    return _DISPLAY_SPAN.sub(display, markdown)


def _double_single_dollars(markdown: str) -> str:
    """A formula between single `$`s, as the blog's lint finds one, written
    between `$$`s (outside code and existing $$ spans); a price is left. A
    line with TeX glued to a single `$` ("Adapter$^{H}$") is left for the
    validator: pairing its dollars would swallow the prose between them."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    code = indented_code_lines(lines)
    in_display = False  # inside a $$ block over several lines
    for k, line in enumerate(lines):
        if roles[k] != "prose" or k in code:
            continue
        if not line.strip():
            continue  # a $$ block stays open across a blank line (the lint's too)
        # `$$` inside inline code opens nothing.
        line_dollars = _CODE_SPAN.sub("", line).count("$$")
        prefix = ""
        if in_display:
            if line_dollars % 2 == 0:
                continue
            # The block closes on this line: the text after it is prose.
            closed, line = line.split("$$", 1)
            prefix = closed + "$$"
        opens = (
            _CODE_SPAN.sub("", line).count("$$") % 2 == 1
            if prefix
            else line_dollars % 2 == 1
        )
        head, tail = line.rsplit("$$", 1) if opens else (line, None)
        out, pos = [], 0
        for kept in _KEPT_SPANS.finditer(head):
            out.append(_doubled(head[pos : kept.start()]))
            out.append(kept.group(0))
            pos = kept.end()
        out.append(_doubled(head[pos:]))
        doubled = "".join(out)
        if LONE_DOLLAR_TEX.search(_KEPT_SPANS.sub("", doubled)):
            # TeX still glued to a single `$` ("Adapter$^{H}$"): the pairing
            # went wrong on this line, so it stays as written.
            in_display = opens
            continue
        lines[k] = prefix + doubled + ("" if tail is None else "$$" + tail)
        # Text after an unpaired $$ opens a block: math, left alone.
        in_display = opens
    return "\n".join(lines)


def _doubled(text: str) -> str:
    text = BLOG_SINGLE_DOLLAR_MATH.sub(lambda m: f"${m.group(0)}$", text)
    return DIGIT_DOLLAR_TEX.sub(lambda m: f"${m.group(0)}$", text)


def normalize_math(markdown: str) -> str:
    """Rewrite math delimiters and escaping to the blog's ``$$`` convention."""
    text = _rewrite_spans(_fold_glued_runs(_double_single_dollars(markdown)))
    text = _isolate_display_blocks(text)
    text = _isolate_nested_displays(text)
    folded = _fold_spaced_runs(text)
    if folded != text:
        # A display it moved to the item's column may be glued to another.
        folded = _isolate_nested_displays(folded)
    text = folded
    text = _vert_inline_bars(text)
    text = _unnest_text_math(text)
    return collapse_blank_runs(text)


# The blog lint's own reading of a body (script/lint-posts.rb), ported so the
# checks that mirror it see the same lines. Its fence opens on a
# line starting with 3+ backticks or tildes after any whitespace, blockquote
# markers removed first (``fences``): a fence inside a
# blockquote ("> ```") is code too. An indented code block is prose, so math
# in it is checked like any other line.
BLOG_FENCE = re.compile(r"\A\s*(`{3,}|~{3,})")
# A code span, opened and closed by the same run of backticks.
BLOG_CODE_SPAN = re.compile(r"(`+).*?\1")
_BLOG_QUOTE = re.compile(r"\A\s*(?:>\s?)+")  # unquote
_BLOG_QUOTED = re.compile(r"\A\s*>")  # a quoted fence
# The roles of a fence's lines: its opener, a line inside it, its closer, and
# the blank line that ends the blockquote of a quoted fence left open.
BLOG_FENCE_ROLES = frozenset({"open", "code", "close", "unclosed"})


def blog_unquote(line: str) -> str:
    """The text of a line after any blockquote markers (lint-posts.rb ``unquote``)."""
    return _BLOG_QUOTE.sub("", line, count=1)


def blog_bare(line: str) -> str:
    """A line as the blog lint reads its math: unquoted, code spans removed
    (lint-posts.rb)."""
    return BLOG_CODE_SPAN.sub("", blog_unquote(line))


def blog_fence_roles(lines: list[str]) -> list[str]:
    """Each line's role as the blog lint assigns it (lint-posts.rb ``fences``
    and the body loop): ``"open"``, ``"code"`` or ``"close"`` (a fence's
    opener, a line inside it, its closer), ``"unclosed"`` (the blank line that
    ends the blockquote of a quoted fence left open), ``"display"`` (a line of
    a ``$$`` display block opened on a line starting with ``$$``, delimiters
    included) or ``"prose"``.

    A fence marker starts its line once blockquote markers are removed, so a
    fence inside a blockquote ("> ```") is code too. A bare fence closes only
    on a line of its own character, at least as long, with nothing else on
    it: a "> ```" line inside a bare ```markdown block is part of its example.
    A quoted fence closes on such a line after its quote markers, or ends
    unclosed at the first blank line, where its blockquote ends; a bare one
    left open runs to the end.
    """
    roles: list[str] = []
    fence: str | None = None
    quoted = False  # the open fence started inside a blockquote
    block = False  # inside a multi-line display block
    para = False  # a paragraph with an odd number of $$ is open
    for line in lines:
        text = blog_unquote(line)
        if fence is None:
            if m := BLOG_FENCE.match(text):
                fence = m.group(1)
                quoted = bool(_BLOG_QUOTED.match(line))
                roles.append("open")
                continue
        elif quoted and not line.strip():
            fence = None
            roles.append("unclosed")
            continue
        elif re.fullmatch(
            f"{re.escape(fence[0])}{{{len(fence)},}}",
            (text if quoted else line).strip(),
        ):
            fence = None
            roles.append("close")
            continue
        else:
            roles.append("code")
            continue
        bare = BLOG_CODE_SPAN.sub("", text)
        odd = bare.count("$$") % 2 == 1
        if para and not bare.strip():
            para = False
        if block or (odd and not para and bare.lstrip().startswith("$$")):
            if odd:
                block = not block
            roles.append("display")
            continue
        if odd:
            para = not para
        roles.append("prose")
    return roles


def blog_line_roles(lines: list[str]) -> list[str]:
    """:func:`blog_fence_roles` with a fence's lines all ``"fence"``."""
    return [
        "fence" if role in BLOG_FENCE_ROLES else role
        for role in blog_fence_roles(lines)
    ]


def blog_unclosed_fence_lines(lines: list[str]) -> list[int]:
    """Indexes of the openers of the fences the blog lint finds never closed
    (:func:`blog_fence_roles`): each quoted fence its blockquote ends
    (lint-posts.rb) and one still open at the end."""
    unclosed: list[int] = []
    opened: int | None = None
    for i, role in enumerate(blog_fence_roles(lines)):
        if role == "open":
            opened = i
        elif role in ("close", "unclosed"):
            if role == "unclosed" and opened is not None:
                unclosed.append(opened)
            opened = None
    if opened is not None:
        unclosed.append(opened)
    return unclosed


def has_math(markdown: str) -> bool:
    """Whether the Markdown has ``$$`` outside code, as the blog lint decides
    a post needs ``use_math: true`` (lint-posts.rb): on any
    line outside its fences, code spans removed. Math in an indented code
    block counts, as it does there; math in a fence inside a blockquote does
    not."""
    lines = markdown.split("\n")
    return any(
        role != "fence" and "$$" in blog_bare(line)
        for line, role in zip(lines, blog_line_roles(lines), strict=True)
    )
