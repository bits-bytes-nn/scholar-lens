"""Assemble the published Markdown documents (Jekyll front matter + body).

Reviews, summaries and technical guides share one front-matter renderer; each
artifact adds its own body layout and reference list here, so the pipelines
only produce content and never format posts themselves.

Blog conventions encoded here: no ``author`` key (the blog's feed reads it as
the post author); paper posts name the publishing organization in
``paper_author`` and carry a translated ``subtitle``; the body never has an H1;
``use_math`` is set only when the post contains math.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from datetime import date as date_type
from typing import Protocol

from scholar_lens.domain.conventions import BlogPost, PostConventions
from scholar_lens.domain.guide.models import TechGuide
from scholar_lens.domain.ids import bare_doi, normalize_arxiv_id
from scholar_lens.domain.markdown.front_matter import (
    split_front_matter,
    split_front_matter_text,
)
from scholar_lens.domain.markdown.links import (
    link_list,
)
from scholar_lens.domain.markdown.math import has_math, normalize_math
from scholar_lens.domain.paper.models import Paper, ReviewText
from scholar_lens.domain.tags import normalize_tags
from scholar_lens.domain.text import (
    escape_yaml_double_quoted,
    first_sentence,
    is_placeholder,
)


class BlogCategories(Protocol):
    """The blog's lead category label of each artifact type (the GitHub
    settings of the run's configuration)."""

    @property
    def review_category(self) -> str: ...

    @property
    def summary_category(self) -> str: ...

    @property
    def tech_guide_category(self) -> str: ...


_LEADING_H1 = re.compile(r"\A\s*#[ \t]+(?P<title>[^\n]+)\n?")
_MD_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def _quoted(value: str) -> str:
    return f'"{escape_yaml_double_quoted(value)}"'


def _quoted_list(values: list[str]) -> str:
    return ", ".join(_quoted(v) for v in values if v)


def _slug(value: str) -> str:
    """Category slug: entity-free, whitespace collapsed to hyphens."""
    return "-".join(html.unescape(value).split())


def render_front_matter(
    *,
    title: str,
    date: datetime,
    categories: list[str],
    tags: list[str],
    cover: str,
    use_math: bool,
    subtitle: str | None = None,
    paper_author: str | None = None,
    paper_doi: str | None = None,
    seo_title: str | None = None,
    description: str | None = None,
    lang: str | None = None,
    translation_id: str | None = None,
    modified: date_type | None = None,
) -> str:
    """Render Jekyll front matter; every scalar is YAML-escaped and optional
    keys are omitted when empty. ``modified`` is the day a published post
    was replaced (the blog's ``<lastmod>`` and ``dateModified``)."""
    lines = ["---", "layout: post", f"title: {_quoted(title)}"]
    if seo_title:
        lines.append(f"seo_title: {_quoted(seo_title)}")
    if subtitle:
        lines.append(f"subtitle: {_quoted(subtitle)}")
    lines.append(f"date: {date.strftime('%Y-%m-%d %H:%M:%S')}")
    if modified:
        lines.append(f"modified: {modified.isoformat()}")
    if paper_author:
        lines.append(f"paper_author: {_quoted(paper_author)}")
    if paper_doi:
        lines.append(f"paper_doi: {_quoted(paper_doi)}")
    if description:
        lines.append(f"description: {_quoted(description)}")
    lines += [
        f"categories: [{_quoted_list(categories)}]",
        f"tags: [{_quoted_list(tags)}]",
        f"cover: {cover}",
    ]
    if use_math:
        lines.append("use_math: true")
    if lang:
        lines.append(f"lang: {_quoted(lang)}")
    if translation_id:
        lines.append(f"translation_id: {_quoted(translation_id)}")
    return "\n".join([*lines, "---", ""])


def split_leading_h1(body: str) -> tuple[str | None, str]:
    """Return ``(h1_text, rest)`` when the body opens with an H1 heading."""
    m = _LEADING_H1.match(body)
    if not m:
        return None, body
    return m.group("title").strip(), body[m.end() :]


def _paper_author(paper: Paper) -> str | None:
    """The organization that published the paper (never people's names)."""
    affiliation = html.unescape(paper.attributes.affiliation).strip()
    return None if is_placeholder(affiliation) else affiliation


def _paper_doi(paper: Paper) -> str | None:
    """The DOI the blog looks the citation count up by: the arXiv DOI for an
    arXiv paper (the blog backfills older posts the same way), else the
    paper's own DOI as the blog lint takes it (:func:`constants.bare_doi`:
    no URL or ``doi:`` prefix, an arXiv DOI without its version); None when
    it is no bare DOI."""
    arxiv_id = normalize_arxiv_id(paper.arxiv_id)
    if arxiv_id:
        return bare_doi(f"10.48550/arXiv.{arxiv_id}")
    return bare_doi(paper.doi)


@dataclass
class PostMeta:
    """Taxonomy decided in code from the model's proposals and the spec;
    ``date``, ``lang`` and ``translation_id`` are set when the post replaces
    a published one (its values: a translated post keeps its pair), and
    ``modified`` to the day it does."""

    topic: str | None
    cover: str
    tags: list[str]
    seo_title: str | None = None
    date: datetime | None = None
    lang: str | None = None
    translation_id: str | None = None
    modified: date_type | None = None


_COVER_LINE = re.compile(r"^cover: .*$", re.MULTILINE)


def with_spec_cover(markdown: str, spec: PostConventions) -> tuple[str, str | None]:
    """``markdown`` with its front matter's ``cover`` recomputed from its
    ``categories`` (``[<type>, <topic>]``) by ``spec``
    (:meth:`PostConventions.cover_for`, as :func:`build_post_meta` sets it),
    and the new cover when it changed (else ``None``). A post whose type
    ``spec`` does not know is left for the validator to reject."""
    front, _, _ = split_front_matter(markdown)
    categories = (front or {}).get("categories")
    if not (isinstance(categories, list) and len(categories) == 2):
        return markdown, None
    category_type, topic = str(categories[0]), str(categories[1])
    if category_type not in spec.types:
        return markdown, None
    cover = spec.cover_for(category_type, topic)
    if front is None or front.get("cover") == cover:
        return markdown, None
    text, body = split_front_matter_text(markdown)
    text, replaced = _COVER_LINE.subn(f"cover: {cover}", text, count=1)
    return (text + body, cover) if replaced else (markdown, None)


def resolve_topic(raw: str, spec: PostConventions) -> str | None:
    """Map a proposed category onto a spec topic (exact, slug or case match)."""
    wanted = _slug(raw).lower()
    for topic in spec.topics:
        if topic.lower() == wanted:
            return topic
    return None


# Words a cut title should not end on ("… Reasoning via").
_TRAILING_FUNCTION_WORDS = frozenset(
    "a an and as at by for from in into of on or the to via vs with &".split()
)


def _function_word(word: str) -> bool:
    """A trailing word to drop: a function word as a title writes it ("and",
    "And", "vs."), never an acronym or a label letter ("OR", "Model A")."""
    bare = word.rstrip(".")
    return bare.lower() in _TRAILING_FUNCTION_WORDS and not (
        bare.isupper() and bare.isalpha()
    )


def cut_title(title: str, limit: int) -> str:
    """``title`` (whitespace collapsed) cut to ``limit`` at a word boundary,
    without a trailing function word or punctuation."""
    whole = " ".join(title.split())
    title = whole.strip(" :") or whole
    if len(title) <= limit:
        return title
    head = title[: limit + 1]
    head = head.rsplit(" ", 1)[0] if " " in head else head[:limit]
    words = head.rstrip(" :,-–—&").split(" ")
    while len(words) > 1 and _function_word(words[-1]):
        words.pop()
    cut = " ".join(words).rstrip(" :,-–—&")
    return (cut or title)[:limit]


def shorten_title(title: str, limit: int) -> str | None:
    """A paper's ``seo_title`` for a title over ``limit``: the part before
    the colon when it is at least a third of ``limit`` (a name with its
    claim, not a bare "GEPA"), else the title cut at a word boundary
    (:func:`cut_title`), which keeps the name first as the extraction prompt
    asks."""
    title = " ".join(title.split())
    if len(title) <= limit:
        return None
    # ": " only: a colon inside a word ("re:Invent", "10:30") is no subtitle.
    head, colon, _ = (part.strip() for part in title.partition(": "))
    if colon and limit // 3 <= len(head) <= limit:
        return head
    return cut_title(title, limit)


def build_post_meta(
    *,
    title: str,
    category_type: str,
    proposed_topic: str,
    specific_tags: list[str],
    controlled_tags: list[str],
    proposed_seo_title: str | None,
    spec: PostConventions,
    known_tags: list[str] | None = None,
    published: BlogPost | None = None,
    today: date_type | None = None,
) -> PostMeta:
    """Normalize tags, resolve the topic/cover and pick a ``seo_title``.

    A post that replaces the ``published`` one keeps its topic and date (the
    post's URL is built from both) and its ``lang``/``translation_id`` (the
    blog pairs translations by them), whatever the model proposes now, and
    is ``modified`` on ``today`` (UTC by default), so the blog tells search
    engines it changed.

    Anything that still breaks a convention (an unknown topic, a retired tag)
    is left for the post validator to reject, never silently patched.
    """
    topic = published.topic if published else resolve_topic(proposed_topic, spec)
    selection = normalize_tags(
        specific_tags, controlled_tags, title=title, spec=spec, known_tags=known_tags
    )
    # What the <title> may hold besides its suffix (" 논문 리뷰" on a Korean
    # paper post, the conventions' title_suffix).
    limit = spec.title_room(category_type, published.lang if published else None)
    seo = (proposed_seo_title or "").strip() or None
    if len(title) <= limit:
        seo = None
    elif not seo or len(seo) > limit or spec.seo_title_too_thin(seo):
        seo = shorten_title(title, limit)
    return PostMeta(
        topic=topic,
        cover=spec.cover_for(category_type, topic or ""),
        tags=selection.tags,
        seo_title=seo,
        date=published.date if published else None,
        lang=published.lang if published else None,
        translation_id=published.translation_id if published else None,
        modified=_modified(published, today or datetime.now(UTC).date()),
    )


def _modified(published: BlogPost | None, today: date_type) -> date_type | None:
    """The ``modified`` day of a post that replaces ``published``: today,
    unless that is the day it went up (its file name's date), which the blog
    would date before the publishing time."""
    if published is None:
        return None
    name = published.path.rsplit("/", 1)[-1]
    try:
        posted = date_type.fromisoformat(name[:10])
    except ValueError:
        return today
    return today if today > posted else None


def paper_post_meta(
    paper: Paper,
    category_type: str,
    spec: PostConventions,
    known_tags: list[str] | None = None,
    published: BlogPost | None = None,
) -> PostMeta:
    attributes = paper.attributes
    return build_post_meta(
        title=paper.title,
        category_type=category_type,
        proposed_topic=html.unescape(attributes.category),
        specific_tags=attributes.keywords,
        controlled_tags=attributes.controlled_tags,
        proposed_seo_title=attributes.seo_title,
        spec=spec,
        known_tags=known_tags,
        published=published,
    )


def paper_front_matter(
    paper: Paper,
    category_type: str,
    meta: PostMeta,
    *,
    body: str = "",
    subtitle: str | None = None,
    description: str | None = None,
) -> str:
    """Front matter for a review or summary of ``paper``; ``body`` decides
    ``use_math``."""
    categories = [category_type] + ([meta.topic] if meta.topic else [])
    return render_front_matter(
        # The page prints it as HTML: a tag in a paper's title ("<think>")
        # keeps its name, not its brackets.
        title=_TAG_BRACKETS.sub(r"\1", paper.title),
        seo_title=meta.seo_title,
        subtitle=subtitle,
        date=meta.date or paper.published,
        paper_author=_paper_author(paper),
        # The blog looks up the paper's live citation count by it.
        paper_doi=_paper_doi(paper),
        description=description,
        categories=categories,
        tags=meta.tags,
        cover=meta.cover,
        use_math=has_math(body),
        lang=meta.lang,
        translation_id=meta.translation_id,
        modified=meta.modified,
    )


def _paper_references(paper: Paper, extra_links: list[tuple[str, str]]) -> str:
    links = [
        (paper.title, str(paper.pdf_url)),
        *(
            ("/".join(str(r).rstrip("/").split("/")[-2:]) or str(r), str(r))
            for r in paper.repo_urls
        ),
        *extra_links,
    ]
    return f"\n\n- - -\n### References\n{link_list(links)}\n"


def same_as_title(candidate: str, title: str) -> bool:
    """A subtitle that only repeats the title (case and spacing ignored)."""
    return " ".join(candidate.split()).casefold() == " ".join(title.split()).casefold()


# A derived subtitle keeps a whole first sentence up to _SUBTITLE_MAX
# characters; longer ones are cut near _SUBTITLE_CUT (clause or word boundary)
# and end with "…".
_SUBTITLE_MAX = 80
_SUBTITLE_CUT = 60
_QUESTION_LABEL = re.compile(r"^\*\*[^*\n]*\?\*\*\s*")
_LABEL = re.compile(r"^\*\*[^*\n]{1,30}:\*\*\s*|^\*\*[^*\n]{1,30}\*\*:\s*")


def _plain(text: str) -> str:
    """Inline Markdown reduced to plain text: links keep their text, code
    keeps its content, paired emphasis markers go (an intraword ``_`` stays)."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`+([^`]*)`+", r"\1", text)
    text = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)
    return " ".join(text.split())


def _shorten_subtitle(text: str) -> str:
    if len(text) <= _SUBTITLE_MAX:
        return text
    head = text[: _SUBTITLE_MAX + 1]
    for boundary in (", ", "; ", " "):
        cut = head.rfind(boundary, _SUBTITLE_CUT // 2, _SUBTITLE_MAX)
        if cut > 0:
            return head[:cut].rstrip(" ,;:") + "…"
    return head[:_SUBTITLE_CUT].rstrip(" ,;:") + "…"


def _lead_sentence(markdown: str) -> str:
    """The first prose sentence of ``markdown`` as plain text (headings,
    tables, math and labels skipped): a last-resort subtitle."""
    for line in markdown.splitlines():
        text = line.strip()
        if not text or text.startswith(("#", "|", "!", "```", "~~~", "- - -")):
            continue
        if "$" in text:
            continue  # a subtitle is plain text; math would leave holes
        text = re.sub(r"^(?:>\s*|[-*]\s+|\d+[.)]\s+)", "", text)
        text = _QUESTION_LABEL.sub("", text)
        text = _LABEL.sub("", text)
        text = first_sentence(_plain(text)).rstrip(".!?。 ")
        if text:
            return _shorten_subtitle(text)
    return ""


def derived_subtitle(explicit: str | None, h1: str | None, title: str) -> bool:
    """True when neither the model's subtitle nor the body's H1 is usable, so
    the post falls back to its first sentence (worth a reviewer's look)."""
    return not any(
        c and c.strip() and not same_as_title(c, title) for c in (explicit, h1)
    )


_TAG_BRACKETS = re.compile(r"<(/?[A-Za-z!][^<>]*)>")


def _subtitle(
    explicit: str | None, h1: str | None, title: str, fallback: str = ""
) -> str | None:
    """The subtitle: the model's, else the body's H1, else the first sentence
    of ``fallback`` (the TL;DR); never one that just repeats the title."""
    for candidate in (explicit, h1, _lead_sentence(fallback)):
        if candidate and candidate.strip() and not same_as_title(candidate, title):
            # The page prints it as HTML: a tag the model wrote ("<think>")
            # keeps its name, not its brackets (the blog's lint rejects one).
            return _TAG_BRACKETS.sub(r"\1", candidate).strip()
    return None


def format_review(
    github_config: BlogCategories,
    paper: Paper,
    review: ReviewText,
    *,
    meta: PostMeta,
) -> str:
    """Front matter → ``## TL;DR`` → body → closing assessment → references."""
    h1, body = split_leading_h1(review.body)
    parts = [f"## TL;DR\n{review.key_takeaways.strip()}", "- - -", body.strip()]
    if review.closing.strip():
        parts.append(review.closing.strip())
    content = normalize_math("\n\n".join(parts))
    front_matter = paper_front_matter(
        paper,
        github_config.review_category,
        meta,
        body=content,
        subtitle=_subtitle(
            review.subtitle, h1, paper.title, fallback=review.key_takeaways
        ),
        description=review.description,
    )
    return f"{front_matter}{content}{_paper_references(paper, [])}"


_LEAD_BLOCKQUOTE = re.compile(r"\A((?:>[^\n]*\n?)+)")


def _summary_lead(body: str) -> tuple[str, str]:
    """``(lead, rest)``: the text of the summary's leading ``> **요약:** …``
    blockquote (label dropped) and the body after it."""
    match = _LEAD_BLOCKQUOTE.match(body)
    if not match:
        return "", body
    lines = [line[1:].strip() for line in match.group(1).splitlines()]
    # Only a label ("**요약:**"): a bold first term ("**LoRA**는") is text.
    text = _LABEL.sub("", " ".join(line for line in lines if line))
    return text, body[match.end() :].lstrip("\n")


def summary_lead(body: str) -> str:
    """The summary's TL;DR text (its leading blockquote)."""
    return _summary_lead(body.lstrip())[0]


def summary_with_tldr(body: str) -> str:
    """Paper posts open with ``## TL;DR``: turn the summary's leading
    ``> **요약:** …`` blockquote into that section (label dropped)."""
    if body.startswith("## TL;DR"):
        return body
    text, rest = _summary_lead(body)
    return f"## TL;DR\n\n{text}\n\n{rest}" if text else rest


def format_summary(
    github_config: BlogCategories,
    paper: Paper,
    result: dict[str, str],
    *,
    meta: PostMeta,
) -> str:
    """Front matter → ``## TL;DR`` → summary sections → references."""
    h1, body = split_leading_h1(result["summary"])
    content = normalize_math(summary_with_tldr(body.strip()))
    front_matter = paper_front_matter(
        paper,
        github_config.summary_category,
        meta,
        body=content,
        subtitle=_subtitle(result.get("subtitle"), h1, paper.title, fallback=content),
        description=result.get("description"),
    )
    links = _MD_LINK.findall(result.get("urls", ""))
    return f"{front_matter}{content}{_paper_references(paper, links)}"


def format_guide(
    github_config: BlogCategories,
    guide: TechGuide,
    *,
    meta: PostMeta,
) -> str:
    """Front matter (``["Tech Guides", <topic>]``) → guide body → sources,
    each linked by its page title (``guide.source_titles``)."""
    _, body = split_leading_h1(guide.body)
    content = normalize_math(body.strip())
    categories = [github_config.tech_guide_category] + (
        [meta.topic] if meta.topic else []
    )
    front_matter = render_front_matter(
        title=guide.topic,
        seo_title=meta.seo_title,
        date=meta.date or datetime.now(UTC),
        description=guide.description or None,
        categories=categories,
        tags=meta.tags,
        cover=meta.cover,
        use_math=has_math(content),
        lang=meta.lang,
        translation_id=meta.translation_id,
        modified=meta.modified,
    )
    titles = guide.source_titles
    sources = link_list((titles.get(url), url) for url in guide.source_urls)
    return f"{front_matter}{content}\n\n- - -\n### Sources\n{sources}\n"


def with_use_math(markdown: str) -> str:
    """``markdown`` with ``use_math: true`` in its front matter exactly when
    its final body has math (decided once the body can no longer change:
    references appended, math normalized, code fenced)."""
    front, body = split_front_matter_text(markdown)
    if not front:
        return markdown
    lines = [
        ln for ln in front.rstrip("\n").split("\n") if not ln.startswith("use_math:")
    ]
    if has_math(body):
        lines.insert(len(lines) - 1, "use_math: true")  # before the closing ---
    return "\n".join(lines) + "\n" + body
