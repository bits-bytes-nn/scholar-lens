r"""Lint + auto-fix a published Markdown post for the blog's kramdown/MathJax quirks.

A companion to :mod:`scholar_lens.domain.markdown.math`. Where that module normalizes math
delimiters, this one catches the *other* recurring blog-rendering failures. It reuses the same
validated code/math-span splitter (:func:`scholar_lens.domain.markdown.math.segments`) so it
never mistakes code for prose or math.

Auto-fixes (deterministic, outside code):

* Remove leftover generation envelope tags (``<explanation>``, ``</summary>``…).
* Turn a body H1 into H2 (the post title comes from the front matter) and
  raise any heading that skips a level, so the outline never jumps.
* Callouts beyond :data:`MAX_CALLOUTS` become plain paragraphs.
* Insert the blank line kramdown needs before a heading glued to the previous
  line.
* **Auto-fix** (deterministic, lossless): escape bare ``<placeholder>`` angle-
  bracket tokens in prose (e.g. ``<none>``, ``<your-namespace>``,
  ``<server-host>``) so kramdown does not parse them as HTML open tags and emit
  a stray ``</...>`` closing tag at the next block boundary. Real inline HTML
  (``<br>``, ``<sup>``, ``<kbd>``, …) and code/math spans are left untouched.

Everything else is a **warning** (logged, never rewritten — a wrong rewrite
would ship a new bug):

* A bare ``|`` inside a math span (kramdown may read it as a table delimiter).
  NOT auto-rewritten: ``\left|``/``array{c|c}`` need the literal ``|``.
* A single-``$ ... $`` span that looks like LaTeX (only ``$$`` renders; it may
  also be a currency amount, so it is not rewritten).
* A LaTeX macro from a non-standard package the blog does NOT define.
* A Markdown link whose target is not an http(s)/site-relative URL.

Writing-rule slips (the paper's numbering, self-references, …) are listed by
:func:`writing_issues` for the editor and the PR checklist.

:func:`drop_unknown_images` is a separate pure helper: it removes image links
whose source is not a known figure of the artifact.

:func:`lint_markdown` returns the auto-fixed text and logs any warnings.
"""

from __future__ import annotations

import html
import logging
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Literal

from scholar_lens.domain.markdown.math import (
    BLOG_CODE_SPAN,
    BLOG_FENCE,
    HANGUL,
    IMAGE,
    LATEX_LIKE,
    QUOTE_PREFIX,
    SINGLE_DOLLAR,
    blog_bare,
    blog_fence_roles,
    blog_line_roles,
    blog_unquote,
    collapse_blank_runs,
    fence_roles,
    in_spans,
    indent_width,
    indented_code_bases,
    indented_code_lines,
    indented_code_test,
    list_column,
    normalize_math,
    open_fence,
    protected_spans,
    segments,
    unglue_fences,
)
from scholar_lens.domain.markdown.tables import TABLE_DELIMITER
from scholar_lens.domain.quoted_notes import normalized

# Macros of non-standard packages that writers commonly emit; base MathJax
# does not load them, so they render as red raw text unless the blog defines
# them. We warn only on this small explicit set rather than allowlisting the
# hundreds of base-MathJax macros (which would mis-warn on valid ones); the
# ones the blog defines (post_conventions.yml math.defined_macros, the list
# _includes/head.html sets) are left out at run time.
_EXTENSION_MACROS = frozenset(
    {
        "coloneqq",  # mathtools
        "eqqcolon",  # mathtools
        "vcentcolon",  # mathtools
        "llbracket",  # stmaryrd
        "rrbracket",  # stmaryrd
        "textsc",  # text mode
    }
)


logger = logging.getLogger(__name__)


def undefined_macros(defined: Collection[str]) -> frozenset[str]:
    """The macros of :data:`_EXTENSION_MACROS` the blog's MathJax does not
    define, given the run's conventions' ``math.defined_macros``."""
    return _EXTENSION_MACROS - set(defined)


# A bare "|" not already escaped or part of \vert/\mid/\| etc.
_BARE_PIPE = re.compile(r"(?<!\\)\|")
# A Markdown link (not an image): text and target.
_MD_LINK = re.compile(r"(?<!\!)\[([^\]]*)\]\(([^)]*)\)")
# LaTeX control words (\foo); \\ and single-char controls (\,, \{) are ignored.
_MACRO = re.compile(r"\\([a-zA-Z]+)")
# A heading line that needs a blank line before it.
_HEADING = re.compile(r"^#{1,6}[ \t]")
# Wrapper tags of the generation prompts; never valid in a post.
ENVELOPE_TAGS: tuple[str, ...] = (
    # The evidence engine's prompt blocks (a writer may echo one).
    "section",
    "evidence",
    "already_written_evidence",
    "paper_names",
    "previous_section_end",
    "reference_material",
    "problems",
    "sentences",
    "section_evidence",
    "earlier_evidence",
    "already_taught",
    "previous_sections",
    "key_targets",
    "explanation",
    "has_more",
    "key_takeaways",
    "closing",
    "subtitle",
    "summary",
    "tags",
    "urls",
    "controlled_tags",
    "section_markdown",
    "grounded_markdown",
    "edit",
    "find",
    "replace",
)
ENVELOPE_TAG = re.compile(rf"</?(?:{'|'.join(ENVELOPE_TAGS)})>")


# What can follow a Korean numbered reference: the end, a space or punctuation,
# or a particle. Anything else continues a word ("그림 3장", "3 절감", "1 절전").
# 가/도/만 are left out on purpose: after a number they read as counters
# ("2가지", "3도", "2만").
_KO_REF_END = r"(?!\w)|(?=에서|에|의|은|는|을|를|이|과|와|로|으로|까지|부터|보다|처럼)"

# The paper's numbering of figures/tables/equations/sections, in prose. A bare
# "<n>장" is a counter ("GPU 2장", "그림 3장"), so only a dotted number counts
# as a chapter; "지표 2" is not "표 2".
NUMBERED_REF = re.compile(
    r"\b(?:Figure|Fig\.|Table|Section|Sec\.|Eq\.|Equation|Algorithm|Theorem|Lemma"
    r"|Proposition|Corollary)\s*\(?\d+"
    rf"|(?<![가-힣])(?:그림|표|수식|식|알고리즘)\s*(?:\(\d+\)|\d+[a-z]?(?:{_KO_REF_END}))"
    rf"|\d+(?:\.\d+)*\s*절(?:{_KO_REF_END})|\d+(?:\.\d+)+장(?:{_KO_REF_END})"
    r"|§\s*\d+"
)

# Real inline HTML tags a post may legitimately use; these must NOT be escaped.
# Everything else that looks like <word ...> in prose is treated as a
# placeholder token (e.g. <none>, <server-host>, <your-namespace>) that kramdown
# would otherwise parse as an HTML open tag, emitting a stray closing tag later.
# The HTML a post writes, as the blog lint knows it (script/lint-posts.rb
# ``HTML_ELEMENTS``): any other ``<name>`` is passed through by kramdown and
# dropped by the browser, so a prompt token (<think>, <input>, <s>) would
# vanish. The last row is an inline <svg>'s children.
BLOG_HTML_ELEMENTS = frozenset(
    """a abbr audio b blockquote br caption center cite code col colgroup dd del
    details dfn div dl dt em figcaption figure h1 h2 h3 h4 h5 h6 hr i iframe img
    ins kbd li mark ol p picture pre q samp script section small source span
    strong sub summary sup svg table tbody td tfoot th thead time tr track u ul
    var video wbr
    circle defs g line path polygon polyline rect text tspan use""".split()
)
# Elements that mean nothing bare: <img> or <a> alone is a token, not markup.
BLOG_NEEDS_ATTRIBUTES = frozenset("a audio iframe img script source video".split())
# An angle-bracket token: an opening/closing/self-closing tag-like run with no
# embedded '<'/'>' or line break and no whitespace-only body. group(1) = optional '/', group(2)
# = the leading name token (letters/digits/_-). We only escape when that name is
# not a real HTML tag, so <br>, <sup>, </table> stay intact but <none>,
# <your-namespace>, <server-host> get escaped.
_ANGLE_TOKEN = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9._-]*)[^<>\n]*?/?>")
# GFM autolinks — ``<https://…>`` / ``<mailto:…>`` / ``<user@host>`` — are valid
# Markdown that kramdown renders as links; escaping them produces dead literal
# text. Recognise and leave them alone (distinct from ``<placeholder>`` tokens).
# A URL autolink only: kramdown's email autolink takes far fewer characters
# than _AUTOLINK's email branch ("<svg/onload=x@y>" is a tag to it).
_URL_AUTOLINK = re.compile(r"<[A-Za-z][A-Za-z0-9+.-]*://[^<>\s]+>")
_AUTOLINK = re.compile(r"<(?:[A-Za-z][A-Za-z0-9+.-]*://[^<>\s]+|[^<>\s@]+@[^<>\s@]+)>")
# Constructs that render poorly on the blog's MathJax: the standalone amsmath
# display environments (use \begin{aligned} inside $$...$$ instead) and \bm (use
# \boldsymbol). Warn-only — fixing requires understanding the equation.
_FRAGILE_MATH = re.compile(r"\\begin\{(align|equation|gather)\*?\}|\\bm\b")


# Math span kinds of the splitter ($$…$$, \(…\), \[…\]).
_MATH_KINDS = ("display", "paren", "bracket")


def _classify_regions(markdown: str) -> list[tuple[int, int, str]]:
    """Return (start, end, kind) for every code/math span, kind in
    {fence, icode, display, paren, bracket}. Used to know which offsets are 'protected'
    (code) or 'math' so prose-only checks skip them."""
    return [(seg.start, seg.end, seg.kind) for seg in segments(markdown)]


TABLE_ROW = re.compile(r"^[ \t]*\|")


def _separate_tables(markdown: str) -> str:
    """Blank lines around a pipe table glued to text above or below it:
    kramdown reads a table run into a paragraph (or a paragraph run into
    it) as plain text with literal pipes. A table glued under a list item is
    indented to the item's content so the list does not end there. Code and
    quotes are left alone."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    code = indented_code_lines(lines)

    def row(k: int) -> bool:
        return (
            0 <= k < len(lines)
            and roles[k] == "prose"
            and k not in code
            and bool(TABLE_ROW.match(lines[k]))
        )

    out: list[str] = []
    i = 0
    while i < len(lines):
        if not (row(i) and row(i + 1) and TABLE_DELIMITER.match(lines[i + 1])):
            out.append(lines[i])
            i += 1
            continue
        end = i + 2
        while row(end):
            end += 1
        before = out[-1] if out else ""
        if before.strip() and not before.lstrip().startswith(">"):
            out.append("")
        rows = lines[i:end]
        column = list_column(lines, i) if before.strip() else None
        if column is not None and indent_width(lines[i]) < column:
            rows = [" " * column + r.lstrip(" \t") for r in rows]  # stay in the item
        out.extend(rows)
        after = lines[end] if end < len(lines) else ""
        # "{: .class}" belongs to the table it follows.
        if after.strip() and not after.lstrip().startswith((">", "{:")):
            out.append("")
        i = end
    return "\n".join(out)


def _fix_headings(markdown: str) -> str:
    """Insert a blank line before any heading glued to the previous line.

    kramdown only recognises a heading when it is preceded by a blank line; a
    heading stuck to the previous paragraph gets absorbed into it. Fenced code
    blocks are skipped so a shell comment like ``# do this`` is never touched.
    """
    fences = [(s, e) for s, e, k in _classify_regions(markdown) if k == "fence"]

    def in_fence(pos: int) -> bool:
        return any(s <= pos < e for s, e in fences)

    lines = markdown.split("\n")
    out: list[str] = []
    offset = 0
    for line in lines:
        line_start = offset
        offset += len(line) + 1  # +1 for the '\n'
        if (
            _HEADING.match(line)
            and not in_fence(line_start)
            and out
            and out[-1].strip() != ""
        ):
            out.append("")
        out.append(line)
    return "\n".join(out)


# A chat-template token ("<|im_start|>"): in prose its "|"s split the line
# into a table, so it is set as inline code.
_CHAT_TOKEN = re.compile(r"<\|[\w.-]+\|>")


def _code_chat_tokens(markdown: str) -> str:
    regions = _classify_regions(markdown)
    protected = [(s, e) for s, e, k in regions if k in ("fence", "icode", *_MATH_KINDS)]
    in_code = indented_code_test(markdown)

    def repl(m: re.Match[str]) -> str:
        if any(s <= m.start() < e for s, e in protected) or in_code(m.start()):
            return m.group(0)
        return f"`{m.group(0)}`"

    return _CHAT_TOKEN.sub(repl, markdown)


def _escape_placeholder_tags(markdown: str, regions: list[tuple[int, int, str]]) -> str:
    """Escape bare ``<placeholder>`` tokens in prose so kramdown doesn't treat
    them as HTML.

    Tokens like ``<none>``, ``<server-host>``, ``<your-namespace>`` in body text
    are parsed by kramdown as HTML open tags; since they're never closed, it
    emits a stray ``</...>`` at the next block boundary, corrupting the render.
    We escape the angle brackets (``<`` -> ``&lt;``, ``>`` -> ``&gt;``) for any
    ``<name ...>`` whose name isn't a real HTML tag (:data:`BLOG_HTML_ELEMENTS`).
    Code spans and math spans are skipped, so shell redirs, generics, and
    ``\\langle`` stay untouched.
    """
    protected = [(s, e) for s, e, k in regions if k in ("fence", "icode", *_MATH_KINDS)]
    in_code = indented_code_test(markdown)  # an indented code block

    def repl(m: re.Match[str]) -> str:
        name = m.group(2).lower()
        bare = not m.group(1) and not m.group(0)[len(m.group(2)) + 1 : -1].strip(" /")
        if name in BLOG_HTML_ELEMENTS and not (bare and name in BLOG_NEEDS_ATTRIBUTES):
            return m.group(0)
        return m.group(0).replace("<", "&lt;").replace(">", "&gt;")

    out: list[str] = []
    pos = 0
    for m in _ANGLE_TOKEN.finditer(markdown):
        # Skipped when any part of it is code or math: a "k<n" in prose must
        # not pair with the ">" of a later callout or inline code.
        if any(s < m.end() and m.start() < e for s, e in protected) or any(
            in_code(i) for i in (m.start(), m.end() - 1)
        ):
            continue
        # A valid GFM autolink (URL/email) must render as a link, not be escaped;
        # a Markdown-escaped "\\<name\\>" already renders as text.
        if (
            _AUTOLINK.fullmatch(m.group(0))
            or markdown[m.start() - 1 : m.start()] == "\\"
        ):
            continue
        out.append(markdown[pos : m.start()])
        out.append(repl(m))
        pos = m.end()
    out.append(markdown[pos:])
    return "".join(out)


# Active HTML: what makes the reader's browser run code or load another
# document in the blog's origin. A post never needs it (an attack a security
# paper quotes is text), so a tag that has any is shown as text, whoever
# wrote it. Decided on what a browser reads (html.parser: names lower-cased,
# entities decoded, "/" and line breaks between attributes), not on spelling.
_ACTIVE_ELEMENTS = frozenset(
    "script style object embed applet base link meta form frame frameset".split()
)
_ACTIVE_ATTRIBUTES = frozenset({"srcdoc", "formaction"})
_URL_ATTRIBUTES = frozenset(
    "href src action data poster background cite xlink:href srcset".split()
)
_SAFE_SCHEMES = frozenset({"http", "https", "mailto", "tel"})


class _TagReader(HTMLParser):
    """The start tags of a text as a browser reads them (quoted values may
    hold ">"), with where each starts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[
            tuple[str, list[tuple[str, str | None]], tuple[int, int], str]
        ] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, attrs, self.getpos(), self.get_starttag_text() or ""))

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)


def safe_url(value: str) -> bool:
    """Whether a link target is one a post may carry: relative, an anchor,
    http(s), mailto, tel or an inline image (``data:image/``). Control
    characters and spaces a browser ignores are ignored here too
    (``java\\tscript:``)."""
    # Entities as a browser decodes them (a Markdown target is copied into
    # the attribute as written), until they stop changing.
    decoded = value
    while (next_ := html.unescape(decoded)) != decoded:
        decoded = next_
    url = "".join(ch for ch in decoded if ch > " " and ch != "\x7f").lower()
    scheme, colon, rest = url.partition(":")
    if not colon or any(ch in scheme for ch in "/?#"):
        return True  # relative or an anchor
    return scheme in _SAFE_SCHEMES or (scheme == "data" and rest.startswith("image/"))


def _active(name: str, attrs: list[tuple[str, str | None]]) -> bool:
    if name in _ACTIVE_ELEMENTS:
        return True
    for attr, value in attrs:
        if attr.startswith("on") or attr in _ACTIVE_ATTRIBUTES:
            return True
        if attr in _URL_ATTRIBUTES and value is not None:
            urls = (
                [u.strip().split(" ")[0] for u in value.split(",")]
                if attr == "srcset"
                else [value]
            )
            if not all(safe_url(u) for u in urls):
                return True
    return False


def _read_tags(
    text: str,
) -> list[tuple[str, list[tuple[str, str | None]], tuple[int, int], str]]:
    # No except: a parser failure here must not read as "no active HTML".
    reader = _TagReader()
    reader.feed(text)
    reader.close()
    return reader.tags


# A link or image destination ("](dest") and a link definition's target
# ("]: dest"), wherever they sit: in a blockquote or list item too, and
# after link text with brackets in it.
_DESTINATION = re.compile(
    # An inline target, after link text that may hold brackets.
    r"\]\([ \t]*(?P<inline><[^>\n]*>|[^)\s]+)"
    # A definition, at a line's start (after quote and list markers, not a
    # footnote's "[^1]:"): its whole target up to an optional title, since
    # a tab or space inside it reaches the attribute too.
    r"|^(?:[ \t]*(?:>|[-*+]|\d+[.)]))*[ \t]*\[(?!\^)[^\]\n]+\]:[ \t]*"
    r"(?P<defined><[^>\n]*>|.+?)"
    r"(?:[ \t]+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\)))?[ \t]*$",
    re.MULTILINE,
)
# Where a tag may start.
_TAG_OPEN = re.compile(r"<[A-Za-z]")


def _tag_end(text: str, start: int) -> int:
    """The end (exclusive) of the start tag opening at ``start``, as the HTML
    tokenizer reads it: a quoted attribute value (after "=") runs to its
    closing quote, and the first ">" outside one ends the tag; -1 when it
    never ends."""
    i, n = start + 1, len(text)
    while i < n:
        ch = text[i]
        if ch == ">":
            return i + 1
        if ch == "=":
            i += 1
            while i < n and text[i] in " \t\n\r\f":
                i += 1
            if i < n and text[i] in "\"'":
                close = text.find(text[i], i + 1)
                if close == -1:
                    return -1
                i = close + 1
                continue
            continue
        i += 1
    return -1


# A kramdown attribute list ("{: .class #id key=value}").
# (kramdown accepts one across lines, so the pattern ends at its brace.)
_ATTRIBUTE_LIST = re.compile(r"\{:[^}]*\}")


def escape_active_html(markdown: str) -> str:
    """``markdown`` without what would run code in a reader's browser,
    outside code and math: an active HTML tag (read by a parser, as a
    browser reads it) is shown as text, an unsafe link or image target
    points nowhere (``#``), and a kramdown attribute list that sets an
    attribute (``{: onclick=...}``) is shown as text; a list of classes and
    ids stays."""
    regions = _classify_regions(markdown)
    protected = [(s, e) for s, e, k in regions if k in ("fence", "icode", *_MATH_KINDS)]
    in_code = indented_code_test(markdown)

    def inside(start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in protected) or any(
            in_code(i) for i in (start, max(start, end - 1))
        )

    edits: list[tuple[int, int, str]] = []
    # Tags, read on the text with code and math blanked (positions kept).
    blank = list(markdown)
    for s, e in protected:
        for i in range(s, e):
            if blank[i] != "\n":
                blank[i] = " "
    # Each "<" that may open a tag is read on its own: a parser reading the
    # whole text would let an opener kramdown prints as text ("<?x", "<!x",
    # "<!--") swallow the tag after it.
    blanked = "".join(blank)
    for m in _TAG_OPEN.finditer(blanked):
        start = m.start()
        end = _tag_end(blanked, start)
        if end == -1 or inside(start, end):
            continue
        text = markdown[start:end]
        if _URL_AUTOLINK.fullmatch(text) and "=" not in text and safe_url(text[1:-1]):
            # A link kramdown renders (<https://x/online_serving>), not a tag
            # with an "on…" attribute.
            continue
        if any(_active(name, attrs) for name, attrs, _, _ in _read_tags(text)):
            edits.append((start, end, text.replace("<", "&lt;").replace(">", "&gt;")))
    for m in _DESTINATION.finditer(markdown):
        group = "inline" if m.group("inline") is not None else "defined"
        target = m.group(group)
        if not inside(m.start(), m.end()) and not safe_url(target.strip("<>")):
            edits.append((m.start(group), m.end(group), "#"))
    for m in _ATTRIBUTE_LIST.finditer(markdown):
        if "=" in m.group(0) and not inside(m.start(), m.end()):
            edits.append((m.start(), m.start() + 1, "\\{"))
    out, pos = [], 0
    for start, end, text in sorted(edits):
        if start < pos:
            continue  # inside an earlier edit
        out += [markdown[pos:start], text]
        pos = end
    out.append(markdown[pos:])
    return "".join(out)


def _fills_its_lines(markdown: str, start: int, end: int) -> bool:
    line_start = markdown.rfind("\n", 0, start) + 1
    line_end = markdown.find("\n", end)
    line_end = len(markdown) if line_end == -1 else line_end
    return not (markdown[line_start:start] + markdown[end:line_end]).strip()


def _warn_pipes_in_math(markdown: str, regions: list[tuple[int, int, str]]) -> None:
    """Warn about a bare ``|`` left inside an inline math span (kramdown may
    read it as a table-cell delimiter). ``normalize_math`` already rewrote the
    rest to ``\\vert`` (the same symbol, also after ``\\left``/``\\right``);
    what remains sits in ``\\text{}`` or an ``array{c|c}`` column spec, where
    the fix depends on intent. A display block on its own lines is safe."""
    for ms, me, kind in regions:
        if kind not in _MATH_KINDS or _fills_its_lines(markdown, ms, me):
            continue
        if _BARE_PIPE.search(markdown[ms:me]):
            logger.warning(
                "Markdown lint: bare '|' inside math %r — kramdown may read it as "
                "a table delimiter. Use \\lvert ... \\rvert or \\mid instead.",
                markdown[ms:me][:60],
            )


def _warn_fragile_math(markdown: str, regions: list[tuple[int, int, str]]) -> None:
    """Warn about amsmath display environments / ``\\bm`` that the blog's MathJax
    renders poorly. NOT auto-rewritten (the right replacement depends on the
    equation); the generator prompts are told to avoid these."""
    seen: set[str] = set()
    for ms, me, kind in regions:
        if kind not in _MATH_KINDS:
            continue
        for m in _FRAGILE_MATH.finditer(markdown[ms:me]):
            seen.add(m.group(0))
    if seen:
        logger.warning(
            "Markdown lint: math uses %s — these render poorly on the blog's "
            "MathJax. Use \\begin{aligned}...\\end{aligned} inside $$...$$ and "
            "\\boldsymbol instead of \\bm.",
            sorted(seen),
        )


# A single-$ span that starts with a letter and holds no Hangul is a formula
# ("$O(n)$", "$Q, K, V$"); a price starts with a digit.
_LETTER_LED = re.compile(r"[A-Za-z]")


def _warn_single_dollar(markdown: str, regions: list[tuple[int, int, str]]) -> None:
    code = [(s, e) for s, e, k in regions if k in ("fence", "icode", "display")]
    for m in SINGLE_DOLLAR.finditer(markdown):
        if any(s <= m.start() < e for s, e in code):
            continue
        body = m.group(0)[1:-1]
        if not (
            LATEX_LIKE.search(body)
            or (_LETTER_LED.match(body) and not HANGUL.search(body))
        ):
            continue  # most likely a currency amount ("$5", "$1.2M")
        logger.warning(
            "Markdown lint: single-$ math %r will NOT render on the blog (use "
            "$$ ... $$); left as-is in case it is a currency amount.",
            m.group(0)[:60],
        )


def _warn_undefined_macros(
    markdown: str, regions: list[tuple[int, int, str]], defined: Collection[str]
) -> None:
    """Warn when math uses a macro from the known-problematic set (non-standard
    packages the blog doesn't load), which renders as red raw text. We check this
    small explicit set rather than allowlisting all of base MathJax."""
    seen: set[str] = set()
    undefined = undefined_macros(defined)
    for ms, me, kind in regions:
        if kind not in _MATH_KINDS:
            continue
        for mm in _MACRO.finditer(markdown[ms:me]):
            if mm.group(1) in undefined:
                seen.add(mm.group(1))
    if seen:
        logger.warning(
            "Markdown lint: math uses macro(s) %s the blog's MathJax does not "
            "define — they will render as red raw text. Replace with a base "
            "MathJax equivalent.",
            sorted(seen),
        )


_LINKED_IMAGE = re.compile(r"\[(!\[[^\]]*\]\([^)]*\))\]\(([^)]*)\)")
_FOLLOWABLE = ("http://", "https://", "/", "#", "mailto:", "tel:")


def unlink_dead_links(markdown: str) -> str:
    """Keep only the text of a link the blog cannot follow, outside code
    and math (``\\mathcal{F}[f](\\omega)`` is no link).

    A target that is not an http(s) URL, a site-relative path or an anchor
    (``../_images/x.svg`` copied from a docs page, ``부록 참조``) fails the
    blog's htmlproofer, and so does an empty-text link (``[](url)``, left when
    the image it wrapped was dropped). The text (or the linked image) stays;
    an empty link goes.
    """
    keep = _in_prose(markdown)

    def image_repl(m: re.Match[str]) -> str:
        if not keep(m.start()) or m.group(2).strip().startswith(_FOLLOWABLE):
            return m.group(0)
        logger.warning("Markdown lint: unlinked image (%s)", m.group(2)[:80])
        return m.group(1)

    def repl(m: re.Match[str]) -> str:
        text, target = m.group(1), m.group(2).strip()
        if not keep(m.start()) or "![" in text:
            return m.group(0)
        if text.strip() and (not target or target.startswith(_FOLLOWABLE)):
            return m.group(0)
        logger.warning("Markdown lint: unlinked [%s](%s)", text[:40], target[:80])
        return text

    markdown = _LINKED_IMAGE.sub(image_repl, markdown)
    keep = _in_prose(markdown)
    return _MD_LINK.sub(repl, markdown)


# The URLs the blog's htmlproofer fails (.github/workflows/jekyll.yml runs it
# with enforce_https, its default): an <a>/<link> href or an <img> src or
# srcset with the http scheme, or protocol-relative ("//host"). In Markdown
# those are inline link and image targets, reference definitions (not
# footnotes), autolinks and the attributes of raw HTML; text in code is no
# link, and a bare URL in prose is not one either (kramdown does not autolink).
_INSECURE_URL = re.compile(
    r"(?P<lead>\]\([ \t]*<?|^[ \t]{0,3}\[(?!\^)[^\]\n]+\]:[ \t]*<?"
    r"|(?<![\w-])(?:href|src)[ \t]*=[ \t]*[\"']?[ \t]*|<(?=http:))"
    r"(?P<url>(?:http:)?//[^\s\"'<>)]*)",
    re.IGNORECASE,
)
_SRCSET = re.compile(
    r"(?<![\w-])srcset[ \t]*=[ \t]*([\"'])(?P<value>.*?)\1", re.IGNORECASE
)
_SRCSET_URL = re.compile(r"(?P<lead>(?:^|,)[ \t]*)(?P<url>(?:http:)?//\S*)", re.I)


def _https(url: str) -> str:
    return "https://" + re.sub(r"^(?:http:)?//", "", url, flags=re.IGNORECASE)


def _upgrade_in_text(text: str) -> str:
    def srcset(m: re.Match[str]) -> str:
        value = _SRCSET_URL.sub(
            lambda u: u.group("lead") + _https(u.group("url")), m.group("value")
        )
        return m.group(0).replace(m.group("value"), value, 1)

    text = _INSECURE_URL.sub(lambda m: m.group("lead") + _https(m.group("url")), text)
    # A link that shows its own URL ("[http://x](https://x)") shows the new one.
    text = _SELF_LABEL.sub(
        lambda m: (
            f"[{m.group('target')}]"
            if m.group("label")[len("http://") :]
            == m.group("target")[len("https://") :]
            else m.group(0)
        ),
        text,
    )
    return _SRCSET.sub(srcset, text)


_SELF_LABEL = re.compile(
    r"\[(?P<label>http://[^\]\s]+)\](?=\((?P<target>https://[^)\s]+)\))"
)


def _code_split(line: str) -> list[tuple[str, bool]]:
    """``line`` as (text, is_code) pieces around its code spans."""
    pieces, pos = [], 0
    for m in BLOG_CODE_SPAN.finditer(line):
        pieces += [(line[pos : m.start()], False), (m.group(0), True)]
        pos = m.end()
    return [*pieces, (line[pos:], False)]


def _link_lines(markdown: str) -> list[int]:
    """Indices of the lines kramdown renders (not fenced or indented code)."""
    lines = markdown.split("\n")
    code = indented_code_lines(lines)
    roles = fence_roles(lines)
    return [i for i in range(len(lines)) if roles[i] == "prose" and i not in code]


def insecure_links(line: str) -> list[str]:
    """The http:// and protocol-relative link targets of one rendered line
    (code spans excluded) that the blog's htmlproofer fails."""
    found: list[str] = []
    for text, is_code in _code_split(line):
        if is_code:
            continue
        found += [m.group("url") for m in _INSECURE_URL.finditer(text)]
        for m in _SRCSET.finditer(text):
            found += [u.group("url") for u in _SRCSET_URL.finditer(m.group("value"))]
    return found


def upgrade_http_links(markdown: str) -> str:
    """Rewrite every link target htmlproofer fails (:func:`insecure_links`)
    to ``https://`` on the same host and path, outside code. Text in code
    (``curl http://localhost:8000``) is left as written."""
    lines = markdown.split("\n")
    for i in _link_lines(markdown):
        if "//" in lines[i]:
            lines[i] = "".join(
                text if is_code else _upgrade_in_text(text)
                for text, is_code in _code_split(lines[i])
            )
    return "\n".join(lines)


def _outside(regions: list[tuple[int, int, str]], kinds: tuple[str, ...]):  # type: ignore[no-untyped-def]
    spans = [(s, e) for s, e, k in regions if k in kinds]
    return lambda pos: not any(s <= pos < e for s, e in spans)


def _in_prose(markdown: str) -> Callable[[int], bool]:
    """Whether an offset of ``markdown`` is outside code and math (every
    delimiter, single ``$`` included): where a link or image rewrite may
    touch the text."""
    protected = in_spans(protected_spans(markdown))
    return lambda pos: not protected(pos)


def _remove_envelope_tags(markdown: str) -> str:
    keep = _outside(_classify_regions(markdown), ("fence", "icode"))
    return ENVELOPE_TAG.sub(
        lambda m: m.group(0) if not keep(m.start()) else "",
        markdown,
    )


def _level_headings(markdown: str, *, warn: bool = True) -> str:
    """Body headings (outside code) on valid levels: an H1 becomes H2 (other
    levels are kept, so the post still opens with ``## TL;DR``), and a heading
    more than one level below the previous one is raised to the next level."""
    fences = [(s, e) for s, e, k in _classify_regions(markdown) if k == "fence"]
    lines = markdown.split("\n")
    out, offset, previous = [], 0, 1
    for line in lines:
        match = _HEADING_LINE.match(line)
        if match and not any(s <= offset < e for s, e in fences):
            hashes = len(match.group(1))
            level = min(max(hashes, 2), previous + 1)
            if warn and level != hashes:
                logger.warning(
                    "Markdown lint: heading '%s' moved to level %d.", line, level
                )
            out.append("#" * level + line[hashes:])
            previous = level
        else:
            out.append(line)
        offset += len(line) + 1
    return "\n".join(out)


def close_open_fence(text: str) -> str:
    """Close a code fence a writer left open at the end of its section, so the
    rest of the post is not read as code."""
    opener = open_fence(text)
    return f"{text.rstrip()}\n{opener}" if opener else text


def _file_name(source: str) -> str:
    return source.split("?", 1)[0].split("#", 1)[0].rsplit("/", 1)[-1]


def _host(source: str) -> str:
    """The host of a URL; "" for a local or relative path."""
    match = re.match(r"^(?:[a-z][a-z0-9+.-]*:)?//([^/?#]+)", source, re.I)
    return match.group(1).lower() if match else ""


# arXiv figure names (x1.png) are generic: on arXiv the paper id, not just the
# host, says whose figure it is (any version).
_ARXIV_PAPER_ID = re.compile(r"/(\d{4}\.\d{4,5})(?:v\d+)?/")


def _paper_id(source: str) -> str:
    match = _ARXIV_PAPER_ID.search(source)
    return match.group(1) if match else ""


def drop_unknown_images(markdown: str, known_sources: set[str]) -> str:
    """Remove image links whose source is not a known figure, and every
    repeat of a figure already shown (a post shows each figure once).

    ``known_sources`` holds the artifact's real figure paths/URLs; a link is
    kept when its source is in that set, or when its file name is and it is a
    local/relative path; on the same host as that figure (for arXiv, the same
    paper in any version) it is rewritten to the known source. A same-named
    image on another host is not the figure.
    Anything else is a hallucinated image (e.g. a paper's HTML page used as an
    image) and would render as a broken image.
    """
    known_names: dict[str, dict[tuple[str, str], str]] = {}
    for source in sorted(known_sources):
        name = _file_name(source)
        known_names.setdefault(name, {}).setdefault(
            (_host(source), _paper_id(source)), source
        )
    keep = _in_prose(markdown)
    shown: set[str] = set()

    def once(source: str, image: str) -> str:
        if source in shown:
            logger.warning("Dropping a repeat of image %r", source[:100])
            return ""
        shown.add(source)
        return image

    def repl(m: re.Match[str]) -> str:
        src = m.group(2)
        if not keep(m.start()):
            return m.group(0)
        if src in known_sources:
            return once(src, m.group(0))
        origins = known_names.get(_file_name(src))
        if origins is not None and not _host(src):
            return once(src, m.group(0))
        known = (origins or {}).get((_host(src), _paper_id(src)))
        if known is not None:
            # The same figure under another version or path: point at the
            # source that was actually fetched (another one may 404).
            head, sep, tail = m.group(0).partition("](")
            return once(known, head + sep + tail.replace(src, known, 1))
        logger.warning("Dropping image with unknown source: %r", src[:100])
        return ""

    return IMAGE.sub(repl, markdown)


_CAPTION_LABEL = re.compile(r"^\s*(?:Figure|Fig\.|Table|그림|표)\s*\d+\s*[:.]\s*", re.I)


# The figure marker writers see in their sources (quoted fields; the parser's
# attach_figure_context writes it). One parser, shared with review_plan.
FIGURE_MARKER = re.compile(
    r'\[Image:\s*alt="(?P<alt>[^"]*)",\s*src="(?P<src>[^"]+)"'
    r'(?:,\s*caption="(?P<caption>[^"]*)")?\]'
)
_PLACEHOLDER_ALTS = {"", "refer to caption", "image", "figure"}


def figure_markers_to_images(markdown: str) -> str:
    """Turn any internal ``[Image: alt=…, src=…, caption=…]`` marker a writer
    copied verbatim into a Markdown image (alt from the alt text, or the
    caption's first sentence when the alt is a placeholder)."""
    keep = _outside(_classify_regions(markdown), ("fence", "icode"))

    def repl(m: re.Match[str]) -> str:
        if not keep(m.start()):
            return m.group(0)
        alt = m.group("alt").strip()
        if alt.lower() in _PLACEHOLDER_ALTS:
            caption = (m.group("caption") or "").strip()
            # The vision model's reading label is no part of what the image shows.
            caption = re.sub(
                r"\(Figure analysis, approximate:\s*(.*?)\)?$", r"\1", caption
            ).strip()
            alt = re.split(r"(?<=[.!?])\s", caption, maxsplit=1)[0]
        alt = " ".join(alt.split())[:160].replace("[", "(").replace("]", ")")
        alt = alt.replace("|", "/")  # a bare | would split a table cell
        image = f"![{alt}]({m.group('src')})"
        line_start = markdown.rfind("\n", 0, m.start()) + 1
        if markdown[line_start:].lstrip().startswith("|"):
            return image  # inside a table row: stay on the row
        return f"\n\n{image}\n\n"

    return FIGURE_MARKER.sub(repl, markdown)


def _alt_text(text: str, limit: int = 160) -> str:
    """``text`` flattened into safe alt text, cut at a word boundary."""
    text = re.sub(r"\$\$(.+?)\$\$", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+|[*`{}]", "", text)
    text = " ".join(text.split()).replace("[", "(").replace("]", ")")
    text = text.replace("|", "/")  # a bare | would split a table cell
    if len(text) > limit:
        text = text[: limit + 1].rsplit(" ", 1)[0]
    return text.strip(" ,;:")


def _section_heading_before(markdown: str, start: int) -> str:
    """The nearest heading above ``start`` as plain words (emoji, symbols and
    a question mark removed)."""
    prose = _masked(markdown[:start], ("fence",))
    headings = re.findall(r"^#{2,4}[ \t]+(.+)$", prose, re.MULTILINE)
    if not headings:
        return ""
    words = re.sub(r"[^\w\s·:,()'-]", " ", headings[-1])
    return " ".join(words.split()).strip(" :,")


def fill_image_alts(
    markdown: str, captions: dict[str, str], fallback: str, *, korean: bool
) -> str:
    """Give every image usable alt text.

    In a Korean post (``korean``: the post's language) an alt without Hangul
    (the parser's captions are English) becomes the nearest section heading.
    Otherwise an empty alt gets the figure's caption (without its "Figure 3:"
    label) when the source is known, else ``fallback``.
    """
    keep = _in_prose(markdown)

    def repl(m: re.Match[str]) -> str:
        alt, src = m.group(1).strip(), m.group(2)
        if not keep(m.start()):
            return m.group(0)
        if korean and not HANGUL.search(alt):
            heading = _section_heading_before(markdown, m.start())
            if HANGUL.search(heading):
                return f"![{_alt_text(heading, 80)}]({src}{m.group(3)})"
        if alt:
            return m.group(0)
        caption = captions.get(src) or captions.get(src.rsplit("/", 1)[-1]) or ""
        text = _CAPTION_LABEL.sub("", caption).strip() or fallback
        return f"![{_alt_text(text)}]({src}{m.group(3)})"

    return IMAGE.sub(repl, markdown)


# An English word used as a Korean verb or adjective: its stem followed by a
# 하다/되다 form ("prefill하면서", "swap-in되어", "attention하도록"); the
# particle 한테 ("Claude Code한테") is not one, nor the numeral 한 ("one")
# before a counter and at most a particle ("Python한 줄로", "API한 번에").
_ENGLISH_STEM_ENDING = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z][A-Za-z-]*)"
    r"(?!한테|한\s+(?:줄|개|번|가지|쌍|명|단계|차례)"
    r"(?:으로|에서|[로을를이은는의에씩만도과와])?(?![가-힣]))"
    r"([하한할함합해했되된될됨됩됐돼][가-힣]*)"
)
# "장" and "섹션" also name chapters and config-file sections ("다음 섹션을
# 추가", "다음 섹션에 키를 추가"), so "섹션" counts only with 에서/은/는 and
# the object/subject endings only count for "절".
_SELF_REFERENCE = re.compile(
    r"(?<![가-힣])(?:이|앞|첫|다음|이번)\s*(?:절(?=을|이|가)|섹션(?=에서|은|는)"
    r"|(?:절|장)(?=에서|에|은|는|의|과|까지|부터|[\s.,)]))"
    r"|\b(?:[Tt]his|[Tt]he (?:previous|next)) (?:section|chapter)\b"
)
# A labelled callout: "> **핵심:** …" or "> **핵심**: …" (the colon is what
# separates a label from a bold phrase that starts a quote).
_CALLOUT = re.compile(
    r"^>[ \t]*(?:\*\*[^*\n]{1,30}:\*\*|\*\*[^*\n]{1,30}\*\*:)", re.MULTILINE
)
_CALLOUT_LABEL = re.compile(r"\A(?:\*\*[^*\n]{1,30}:\*\*|\*\*[^*\n]{1,30}\*\*:)[ \t]*")
MAX_CALLOUTS = 3
# Rule hits listed on a PR checklist (the rest are the same kinds of slip).
MAX_WRITING_NOTES = 10


_LINK_TARGET = re.compile(
    r"!\[[^\]\n]*\]\([^)\n]*\)|\]\([^)\n]*\)|<[A-Za-z][A-Za-z0-9+.-]*://[^<>\s]*>|https?://\S+"
    r"|<[A-Za-z][^<>\n]*>"  # raw HTML tags (attribute text is not prose)
)


def _blank(m: re.Match[str]) -> str:
    return " " * len(m.group(0))


def _masked(markdown: str, kinds: tuple[str, ...]) -> str:
    """``markdown`` with the given span kinds blanked out (offsets and line
    breaks kept)."""
    out = markdown
    for s, e, kind in _classify_regions(markdown):
        if kind in kinds:
            out = out[:s] + re.sub(r"[^\n]", " ", out[s:e]) + out[e:]
    return out


def _snippet(text: str, start: int, end: int) -> str:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line = text[line_start : line_end if line_end != -1 else len(text)]
    a, b = max(0, start - line_start - 30), end - line_start + 30
    return " ".join(line[a:b].split())


# A reader-facing note about the writer's own sources ("(미검증)", "제공된 자료에는
# 나와 있지 않습니다"): the pipeline's doubt leaking into the post instead of the
# claim being fixed or dropped.
_VERIFICATION_HEDGE = re.compile(
    r"미검증|\(\s*unverified\s*\)|\bnot (?:yet )?verified\b"
    r"|(?:공식 문서|자료|출처)(?:에서는|에서|에는|에)\s*(?:는\s*)?확인되지 않"
    r"|(?:자료|문서|출처)(?:에는|에서는|에서|에)\s*(?:나와 있지|나오지) 않"
)


# The blog lint's prose rules (script/lint-posts.rb), with its
# patterns and exemptions as they are, so a post passes here exactly when it
# passes there. Translationese with no natural reading (prompts/base.py
# KOREAN_STYLE): a double passive ("되어진", "보여지는") and the calque "에 있어"
# where a particle or a nominalized verb shows it ("에 있어서는", "학습함에
# 있어"). A bare "에 있어서" (also "in" in Korean) and patterns that are normal
# Korean in moderation ("에 대한", "~라는 점") are left to the LLM checkers.
# The conventions' `prose` patterns (the blog's lint compiles them from
# there); tests/unit/test_markdown_lint.py holds these to the reference spec.
TRANSLATIONESE = re.compile(
    r"되어[지진져집]|보여[지진져]|에 있어(?:서[는도의](?! 안)|[는의])|[음함]에 있어(?![야요])"
)
# A sentence ending glued to a colon ("다음과 같습니다:"): end the sentence.
SENTENCE_COLON = re.compile(r"다:")
_QUOTED_SPAN = re.compile(r'"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|「[^」\n]*」')
_REFERENCES_HEADING = re.compile(
    r"\A#{1,6}\s+(?:references|bibliography|참고 ?자료|참고 ?문헌)\b",
    re.IGNORECASE,
)
_ALT_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_DOLLAR_SPAN = re.compile(r"\$\$.*?\$\$")


@dataclass(frozen=True)
class StyleHit:
    """One prose-rule hit: the body line (0-based), the rule and the match."""

    line: int
    rule: Literal["translationese", "colon"]
    match: str


def style_hits(body: str) -> list[StyleHit]:
    """Translationese and colon-ended sentences where the blog lint looks for
    them (lint-posts.rb ``prose``): prose
    lines outside its fences and display blocks, not a heading, a
    blockquote, a table row (indented under a list too) or a line of the
    reference list; quoted spans, image syntax (alt text), code spans and
    ``$$`` spans removed."""
    hits: list[StyleHit] = []
    lines = body.split("\n")
    in_references = False
    for i, (line, role) in enumerate(zip(lines, blog_line_roles(lines), strict=True)):
        if role != "prose":
            continue
        if line.startswith("#"):
            in_references = bool(_REFERENCES_HEADING.match(line))
        if (
            in_references
            or line.startswith("#")
            or line.lstrip().startswith((">", "|"))
        ):
            continue
        text = _DOLLAR_SPAN.sub("", blog_bare(line))
        text = _ALT_IMAGE.sub("", _QUOTED_SPAN.sub("", text))
        for rule, pattern in (
            ("translationese", TRANSLATIONESE),
            ("colon", SENTENCE_COLON),
        ):
            hits += [
                StyleHit(i, rule, m.group(0))  # type: ignore[arg-type]
                for m in pattern.finditer(text)
            ]
    return hits


# A heading written as a Korean sentence (HEADING_STRUCTURE_RULES: a heading
# is a noun phrase): its last word ends in a polite "~요" after a verb
# ending's vowel syllable ("해요", "있어요", "이에요"; nouns such as "개요",
# "필요" and "주요" end otherwise), "~죠", or "~다" as a verb or adjective
# ends (:func:`_declarative`), optional final punctuation.
_HEADING_TEXT = re.compile(r"^#{2,6} (.*\S)[ \t]*$", re.M)
_POLITE = re.compile(
    r"(?:[아어여에예워와해돼봐줘까네래대세나]요|[가-힣]죠|시다)[.!?]?$"
)
# Syllables a "~다" follows as an ending: the copula and the stems and
# tense marks of predicates ("모델이다", "가능하다", "되다", "있다", "했다").
_PREDICATE_BEFORE_DA = frozenset(
    "이하되않없같있었았였했겠렵롭답많좋낫닿크쉽깊높낮옳르리"
)


def _declarative(word: str) -> bool:
    """Whether ``word`` ends in a declarative "~다": after a syllable with a
    final ㄴ (present tense: "한다", "만든다"), after "니" ("합니다"), or
    after a predicate stem or tense mark."""
    word = word.rstrip(".!?")
    if len(word) < 2 or not word.endswith("다"):
        return False
    before = word[-2]
    if not "가" <= before <= "힣":
        return False
    final = (ord(before) - ord("가")) % 28
    # A final ㄴ (present tense) or ㅆ (past tense: "바꿨다").
    return final in (4, 20) or before == "니" or before in _PREDICATE_BEFORE_DA


def _question_in_nga(word: str) -> bool:
    """A question in "~ㄴ가?" ("다른가?", "필요한가?"): the question mark is
    required, as nouns end alike ("전문가")."""
    if not word.endswith("가?") or len(word) < 3:
        return False
    before = word[-3]
    return "가" <= before <= "힣" and (ord(before) - ord("가")) % 28 == 4


def _is_sentence_heading(text: str) -> bool:
    """Whether a heading reads as a Korean sentence: a polite ending
    ("~니다", "~요", "~죠"), a "~ㄴ가?" question (a TL;DR's question headings
    are its own), or a declarative "~다" ending a heading of more than one
    word ("배치를 다시 짠다", "성격이 다른 작업이다") or in the past tense
    ("바꿨다"). A lone word that may be a noun ("판다", "우간다") is left to
    the section review, which reads the heading in context."""
    words = text.split()
    if not words:
        return False
    last = words[-1]
    bare = last.rstrip(".!")
    if _POLITE.search(last) or bare.endswith("니다") or _question_in_nga(last):
        return True
    if not _declarative(last):
        return False
    before = bare[-2]
    past = (ord(before) - ord("가")) % 28 == 20  # a final ㅆ: "바꿨다"
    return past or len(words) > 1


def ends_in_plain_declarative(text: str) -> bool:
    """Whether ``text`` ends as a plain-style Korean sentence ("~한다",
    "~이다"; not the polite "~니다"): what a table cell may not be (a cell
    is a noun phrase or an "입니다" sentence, KOREAN_STYLE)."""
    # A trailing parenthesized note ("(HH)") and closing marks are not the
    # ending.
    bare = text.strip().rstrip(".!?\"'”’」』")
    bare = re.sub(r"(?:\s*(?:\([^()]*\)|\[[^\[\]]*\]))+\s*$", "", bare)
    bare = bare.rstrip(".!?\"'”’」』")
    words = bare.split()
    if not words or words[-1].endswith("니다"):
        return False
    last = words[-1]
    # A number with the copula ("61%다", "3배다").
    if re.search(r"[\d%]다$|\d[가-힣]다$", last):
        return True
    return _declarative(last)


def sentence_headings(markdown: str) -> list[str]:
    """The headings (their text) written as a Korean sentence, outside code
    and math."""
    prose = _masked(markdown, ("fence", "icode", *_MATH_KINDS))
    return [
        m.group(1).strip()
        for m in _HEADING_TEXT.finditer(prose)
        if _is_sentence_heading(m.group(1).strip())
    ]


@dataclass(frozen=True)
class WritingHit:
    """One writing-rule hit: the rule with the text it flags (``rule``),
    that text (``match``) and the line around it (``passage``, "" when the
    hit shows none)."""

    rule: str
    match: str
    passage: str = ""

    @property
    def text(self) -> str:
        """The hit as one line: ``rule: passage``."""
        return f"{self.rule}: {self.passage}" if self.passage else self.rule


def writing_issues(markdown: str) -> list[str]:
    """Deterministic writing-rule violations in a generated post, one line
    each with the offending text, for an editor or reviser to fix
    (:func:`writing_hits` as lines)."""
    return list(dict.fromkeys(h.text for h in writing_hits(markdown)))


def writing_hits(markdown: str) -> list[WritingHit]:
    """Deterministic writing-rule violations in a generated post.

    Covers references to the paper's numbering, an English stem with a Korean
    verb ending ("fine-tune합니다"), the post referring to its own parts
    ("이 절에서"), reader-facing verification hedges ("(미검증)"), a heading
    written as a Korean sentence and single-``$`` math. Code and math are ignored; image alt text and callouts
    are fixed in post-processing instead. The blog's prose rules
    (:func:`style_hits`) are publish-blocking body errors
    (:func:`~scholar_lens.domain.validation.body_errors`), so they are not repeated here.
    """
    # Link and image targets are copied verbatim (a file named "Figure1.png"
    # is not a reference the writer can reword).
    prose = _masked(markdown, ("fence", "icode", *_MATH_KINDS))
    hits: list[WritingHit] = []

    def hit(rule: str, m: re.Match[str]) -> None:
        hits.append(
            WritingHit(rule, m.group(0), _snippet(markdown, m.start(), m.end()))
        )

    # A copied internal figure marker: its caption's numbering is not prose.
    if marker := FIGURE_MARKER.search(prose):
        hits.append(
            WritingHit(
                "copied figure marker (write a Markdown image ![alt](src) instead)",
                marker.group(0),
                marker.group(0)[:80],
            )
        )
        prose = FIGURE_MARKER.sub(_blank, prose)
    prose = _LINK_TARGET.sub(_blank, prose)
    for m in NUMBERED_REF.finditer(prose):
        hit(f"numbered reference '{m.group(0)}' (refer descriptively)", m)
    for m in _ENGLISH_STEM_ENDING.finditer(prose):
        # An acronym used as a verb ("SVD하면") is standard Korean usage.
        if not m.group(1).isupper():
            hit(f"English stem with a Korean ending '{m.group(0)}'", m)
    for m in _SELF_REFERENCE.finditer(prose):
        hit(f"self-reference '{m.group(0).strip()}'", m)
    for m in _VERIFICATION_HEDGE.finditer(prose):
        hit(
            "verification hedge (fix the claim from an official source or drop it)",
            m,
        )
    for m in _HEADING_TEXT.finditer(prose):
        if _is_sentence_heading(m.group(1).strip()):
            hit(
                f"sentence heading '{m.group(1).strip()[:60]}' (write a noun phrase)",
                m,
            )
    code = _masked(markdown, ("fence", "icode", "display"))
    for m in SINGLE_DOLLAR.finditer(code):
        if LATEX_LIKE.search(m.group(0)):
            hits.append(
                WritingHit(
                    f"single-$ math '{m.group(0)[:60]}' (use $$ … $$)", m.group(0)
                )
            )
    return list(dict.fromkeys(hits))


def _issue_kind(issue: str) -> str:
    return re.split(r" '| \(|:", issue, maxsplit=1)[0]


def writing_notes(markdown: str, noted: Collection[tuple[str, str]] = ()) -> list[str]:
    """:func:`writing_issues` for a PR checklist: the first
    :data:`MAX_WRITING_NOTES`, then one line counting the rest by kind.

    A hit that ``noted`` (rule, passage) already names is left out (a
    section's note reported it): same rule, and the two passages agree
    around the flagged text (:func:`same_passage`)."""
    issues = list(
        dict.fromkeys(
            h.text
            for h in writing_hits(markdown)
            if not any(
                rule == h.rule and same_passage(h.match, h.passage, passage)
                for rule, passage in noted
            )
        )
    )
    if len(issues) <= MAX_WRITING_NOTES:
        return issues
    rest = issues[MAX_WRITING_NOTES:]
    kinds = ", ".join(dict.fromkeys(_issue_kind(i) for i in rest))
    return [
        *issues[:MAX_WRITING_NOTES],
        f"…and {len(rest)} more writing-rule hit(s) (kinds: {kinds})",
    ]


def same_passage(match: str, a: str, b: str) -> bool:
    """Whether passages ``a`` and ``b``, each around one occurrence of
    ``match``, are the same place of a text: with markers, citation keys
    and spaces out (:func:`~scholar_lens.domain.quoted_notes.normalized`),
    some occurrence of ``match`` has on each side text one passage's side
    ends (or starts) with the other's. Passages cut at different widths
    from a text with and without its evidence markers agree; the same
    words in another sentence do not."""
    word, a, b = normalized(match), normalized(a), normalized(b)
    if not word:
        return False

    def at(text: str) -> list[int]:
        return [m.start() for m in re.finditer(re.escape(word), text)]

    for i in at(a):
        for j in at(b):
            left_a, left_b = a[:i], b[:j]
            right_a, right_b = a[i + len(word) :], b[j + len(word) :]
            if (left_a.endswith(left_b) or left_b.endswith(left_a)) and (
                right_a.startswith(right_b) or right_b.startswith(right_a)
            ):
                return True
    return False


def callout_lines(markdown: str) -> list[str]:
    """The labelled callout lines of ``markdown`` (without the ``>``)."""
    keep = _outside(_classify_regions(markdown), ("fence", "icode"))
    return [
        m.group(0).lstrip("> \t")
        for m in re.finditer(r"^.*$", markdown, re.MULTILINE)
        if _CALLOUT.match(m.group(0)) and keep(m.start())
    ]


def limit_callouts(markdown: str) -> str:
    """Keep the first :data:`MAX_CALLOUTS` callouts (``> **핵심:** …``); later
    ones become plain paragraphs (the ``>`` markers and the leading bold label
    go, every other word stays). Code is untouched."""
    keep = _outside(_classify_regions(markdown), ("fence", "icode"))
    starts = [m for m in _CALLOUT.finditer(markdown) if keep(m.start())]
    for m in reversed(starts[MAX_CALLOUTS:]):
        end = markdown.find("\n\n", m.end())
        end = len(markdown) if end == -1 else end
        block = markdown[m.start() : end]
        plain = re.sub(r"^>[ \t]?", "", block, flags=re.MULTILINE)
        plain = _CALLOUT_LABEL.sub("", plain, count=1)
        markdown = markdown[: m.start()] + plain + markdown[end:]
    return markdown


def lint_markdown(
    markdown: str, *, warn: bool = True, defined_macros: Collection[str] = ()
) -> str:
    """Auto-fix the safe blog-rendering issues and warn about risky ones.

    Auto-fixed: leftover envelope tags removed; a code fence opener glued
    to a prose line moved to its own (:func:`unglue_fences`); callouts beyond
    :data:`MAX_CALLOUTS` become paragraphs; a body H1 becomes H2 and level
    jumps are raised; a blank line before a heading glued to the previous line, and around a
    pipe table glued to text;
    bare ``<placeholder>`` angle-bracket tokens in prose escaped so kramdown
    doesn't emit stray HTML closing tags; chat-template tokens (``<|im_start|>``)
    set as inline code; http:// and protocol-relative link targets upgraded
    to https:// (:func:`upgrade_http_links`); links the blog cannot follow
    reduced to their text (:func:`unlink_dead_links`). Warned (left untouched,
    since a rewrite could ship a new bug): bare ``|`` in math, fragile amsmath
    envs / ``\\bm``, single-$ inline math and known-undefined macros (those
    of the blog's conventions' ``defined_macros`` are not; ``warn=False``
    skips the warnings). Returns the fixed Markdown.
    """
    fixed = unglue_fences(_remove_envelope_tags(markdown))
    fixed = limit_callouts(fixed)
    fixed = _level_headings(fixed, warn=warn)
    fixed = _fix_headings(fixed)
    fixed = _separate_tables(fixed)
    fixed = _code_chat_tokens(fixed)
    fixed = upgrade_http_links(fixed)
    fixed = unlink_dead_links(fixed)

    # Escape bare <placeholder> tokens before warnings run so region offsets are
    # computed against the final text. Re-classify since escaping shifts offsets.
    fixed = _escape_placeholder_tags(fixed, _classify_regions(fixed))
    fixed = escape_active_html(fixed)

    if not warn:
        return fixed
    regions = _classify_regions(fixed)
    _warn_pipes_in_math(fixed, regions)
    _warn_fragile_math(fixed, regions)
    _warn_single_dollar(fixed, regions)
    _warn_undefined_macros(fixed, regions, defined_macros)
    return fixed


_FENCE_INFO = re.compile(r"^(\s*(?:>\s?)*\s*(?:`{3,}|~{3,}))\s*(\S+)\s+\S.*$")


def _bare_fence_info(markdown: str) -> str:
    """Keep only the language word of a fence's info string: kramdown's GFM
    fence takes one word, and with more (```python title="a.py") it renders
    the block as inline code."""
    lines = markdown.split("\n")
    for i, role in enumerate(fence_roles(lines)):
        if role == "open" and (m := _FENCE_INFO.match(lines[i])):
            lines[i] = m.group(1) + m.group(2)
    return "\n".join(lines)


# A curly quote right after ``=``, ``(``, ``,`` or ``[``: where code opens a
# string. The blog's lint rejects it (CURLY_DELIMITER in script/lint-posts.rb).
_CURLY_DELIMITER = re.compile(r"[=(,\[]\s*[‘’“”]")
_STRAIGHT = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
# A backtick-quoted name in a PDF's code comment comes out as a pair of
# opening single quotes (LaTeX renders ` as ‘): ``# ‘Retrieve‘ will use``.
_BACKTICK_PAIR = re.compile(r"‘([^‘’\s][^‘’\n]*?)‘")
_COMMENT_START = re.compile(r"(?:^|\s)(?:#|//)")


def _straighten_code_quotes(markdown: str) -> str:
    """Straight quotes on a code line whose strings open with curly ones, as
    code copied out of a PDF has them (``print(’Best score:’, x)``), which no
    language reads as a string; and, in a comment, backticks for a name the
    PDF quoted with two opening quotes (``# ‘Retrieve‘ will use``)."""
    lines = markdown.split("\n")
    for i, role in enumerate(fence_roles(lines)):
        if role != "code":
            continue
        if _CURLY_DELIMITER.search(lines[i]):
            lines[i] = lines[i].translate(_STRAIGHT)
        if comment := _COMMENT_START.search(lines[i]):
            at = comment.start()
            lines[i] = lines[i][:at] + _BACKTICK_PAIR.sub(r"`\1`", lines[i][at:])
    return "\n".join(lines)


_RAW_TAG = re.compile(r"(\{%-?\s*(?:end)?raw\s*-?%\})")
_LIQUID = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{\{|\{%")


def _wrap_liquid(markdown: str) -> str:
    """Wrap Liquid-looking text in ``{% raw %}``: Jekyll renders a post as
    Liquid first, so a prompt template's ``{{ question }}`` (even in code)
    would render as nothing. A code block gets raw lines around it; anything
    else is wrapped where it stands. Already-raw text is left alone."""
    lines = markdown.split("\n")
    roles = fence_roles(lines)
    out: list[str] = []
    i = 0
    while i < len(lines):
        if roles[i] == "open":
            end = i + 1
            while end < len(lines) and roles[end] == "code":
                end += 1
            block = lines[i : end + 1]
            # Inside a quote the raw tag carries the quote's "> " too.
            before = blog_unquote(out[-1]).strip() if out else ""
            needs = any(_LIQUID.search(line) for line in block[1:-1] or block)
            if needs and not re.fullmatch(r"\{%-?\s*raw\s*-?%\}", before):
                indent = re.match(r"[ \t>]*", lines[i]).group(0)  # type: ignore[union-attr]
                out += [f"{indent}{{% raw %}}", *block, f"{indent}{{% endraw %}}"]
            else:
                out += block
            i = end + 1
            continue
        out.append(lines[i])
        i += 1
    raw = False
    wrapped: list[str] = []
    for line in out:
        parts = []
        for part in _RAW_TAG.split(line):
            tag = re.fullmatch(r"\{%-?\s*((?:end)?raw)\s*-?%\}", part)
            if tag:
                raw = tag.group(1) == "raw"
            elif not raw:
                part = _LIQUID.sub(
                    lambda m: "{% raw %}" + m.group(0) + "{% endraw %}", part
                )
            parts.append(part)
        wrapped.append("".join(parts))
    return "\n".join(wrapped)


def _fence_indented_code(markdown: str) -> str:
    """Indented code blocks as fenced ones, which kramdown renders the same:
    the blog lint reads an indented block as prose, so a ``<tag>`` or ``$$``
    in a sample there would fail it. The fence sits at the block's base
    column (its list item's content) and the code keeps its own indent."""
    lines = markdown.split("\n")
    bases = indented_code_bases(lines)
    roles = fence_roles(lines)
    code = {i: base for i, base in bases.items() if roles[i] == "prose"}
    if not code:
        return markdown
    out: list[str] = []
    i = 0
    while i < len(lines):
        if i not in code:
            out.append(lines[i])
            i += 1
            continue
        base, end = code[i], i
        j = i + 1
        while j < len(lines) and (j in code or not lines[j].strip()):
            if j in code:
                end = j
            j += 1
        block = [
            line.expandtabs(4)[base + 4 :] if line.strip() else ""
            for line in lines[i : end + 1]
        ]
        runs = [len(m.group(0)) for m in re.finditer(r"`{3,}", "\n".join(block))]
        fence = "`" * max([3, *(n + 1 for n in runs)])
        indent = " " * base
        out += [
            f"{indent}{fence}",
            *(f"{indent}{line}" if line else "" for line in block),
            f"{indent}{fence}",
        ]
        i = end + 1
    return "\n".join(out)


def close_quoted_fences(markdown: str) -> str:
    """Close each fence a blockquote opened and left open, at the end of its
    blockquote (before the blank line that ends it, or at the end of the
    text), with the opener's own quote markers and fence: both lints read a
    bare closer there as prose, so ``close_open_fence`` cannot fix it."""
    lines = markdown.split("\n")
    roles = blog_fence_roles(lines)
    closers: dict[int, str] = {}
    opener: str | None = None
    for i, role in enumerate(roles):
        if role == "open":
            prefix = QUOTE_PREFIX.match(lines[i])
            fence = BLOG_FENCE.match(blog_unquote(lines[i]))
            opener = (
                f"{prefix.group(0).rstrip()} {fence.group(1)}"
                if prefix and fence
                else None
            )
        elif role == "close":
            opener = None
        elif role == "unclosed" and opener:
            closers[i] = opener
            opener = None
    if opener and roles and roles[-1] == "code":
        closers[len(lines)] = opener
    for i in sorted(closers, reverse=True):
        lines.insert(i, closers[i])
    return "\n".join(lines)


# A heading line with text (both users: an empty "## " is no heading here).
_HEADING_LINE = re.compile(r"^(#{1,6})[ \t]+\S")
_FENCE_LINE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def drop_empty_headings(markdown: str) -> str:
    """``markdown`` without headings that head nothing: only blank lines
    follow before a heading of the same or a higher level, or the end (a
    section whose image or markers were removed, a duplicate left in front
    of the real heading). Lines inside code fences are never headings."""
    lines = markdown.split("\n")
    level: list[int] = []  # heading level of each line, 0 for other lines
    fence = ""
    for line in lines:
        if fence:
            level.append(0)
            if line.strip().startswith(fence):
                fence = ""
            continue
        if m := _FENCE_LINE.match(line):
            fence = m.group(1)
            level.append(-1)  # content
            continue
        h = _HEADING_LINE.match(line)
        level.append(len(h.group(1)) if h else (-1 if line.strip() else 0))
    keep = [True] * len(lines)
    for i, lv in enumerate(level):
        if lv <= 0:
            continue
        nxt = next((j for j in range(i + 1, len(lines)) if level[j] != 0), None)
        if nxt is None or 0 < level[nxt] <= lv:
            # The heading and the blank lines after it.
            for j in range(i, nxt if nxt is not None else len(lines)):
                keep[j] = False
    if all(keep):
        return markdown
    out = "\n".join(line for line, k in zip(lines, keep, strict=True) if k)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.rstrip("\n") + "\n" if markdown.endswith("\n") else out.rstrip("\n")


def publish_body(
    markdown: str, *, warn: bool = True, defined_macros: Collection[str] = ()
) -> str:
    """The publisher's body pipeline, in one place: an open fence closed
    (a quoted one where its blockquote ends),
    callouts over the cap unboxed (before the math pass, so a display left in
    an unboxed callout is isolated too), the blog math rules applied, then the
    other auto-fixes of :func:`lint_markdown`, indented code blocks fenced,
    fence info strings cut to the language, curly string quotes in code
    straightened and Liquid-looking text wrapped
    in ``{% raw %}``. Idempotent. ``defined_macros``: the math macros the
    blog defines (the run's conventions)."""
    fenced = _fence_indented_code(close_open_fence(close_quoted_fences(markdown)))
    linted = lint_markdown(
        normalize_math(
            limit_callouts(_straighten_code_quotes(_bare_fence_info(fenced)))
        ),
        warn=warn,
        defined_macros=defined_macros,
    )
    # Last: removed tags and images leave blank-line runs behind.
    return collapse_blank_runs(_wrap_liquid(drop_empty_headings(linted)))
