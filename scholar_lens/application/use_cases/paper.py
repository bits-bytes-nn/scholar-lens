"""``scholar-lens review`` and ``summarize``: resolve → read → write →
publish.

The writer is the sections engine (docs/adr/0005): the parsed paper (text
with figure markers), its attributes and the codebase summary go in; the
review's ``ReviewText`` or the summary's result dict come out, the shapes
the formatter publishes."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

from scholar_lens.application.ports import FigureCheck, PaperTools, UsageTracker
from scholar_lens.application.run import (
    PipelineOutcome,
    RunContext,
    check_post_type,
    find_published_post,
    load_translation_guideline,
    publish_artifact,
    uses_blog,
)
from scholar_lens.domain.conventions import BlogPost
from scholar_lens.domain.jobs import JobRequest
from scholar_lens.domain.markdown.front_matter import split_front_matter
from scholar_lens.domain.markdown.lint import (
    FIGURE_MARKER,
    drop_unknown_images,
    figure_markers_to_images,
    fill_image_alts,
)
from scholar_lens.domain.paper.models import Paper
from scholar_lens.domain.post_format import (
    format_review,
    format_summary,
    paper_front_matter,
    paper_post_meta,
)
from scholar_lens.domain.post_names import title_slug
from scholar_lens.domain.prompts.rules import KOREAN
from scholar_lens.domain.publishing import PublishRequest, build_pr_body
from scholar_lens.domain.tags import controlled_tag_notes, unsupported_tags
from scholar_lens.domain.validation import (
    PaperMetadataError,
    paper_metadata_errors,
    unsourced_table_numbers,
)

logger = logging.getLogger(__name__)


async def run_paper(
    context: RunContext,
    request: JobRequest,
    tracker: UsageTracker,
    tools: PaperTools,
) -> PipelineOutcome:
    """Generate and publish a review (``kind="review"``) or summary."""
    assert request.source is not None  # guaranteed by JobRequest validation
    source = tools.resolve(request.source)
    code_retriever: Any = None
    try:
        # Checked first: a config or S3 failure must not follow the paid stages.
        github = context.config.resources.github
        if request.kind == "summarize":
            check_post_type(
                context.require_conventions(),
                github.summary_category,
                "summary_category",
                artifact="summarize",
                language=context.config.output_language,
                on_blog=uses_blog(context),
            )
        else:
            check_post_type(
                context.require_conventions(),
                github.review_category,
                "review_category",
                artifact="review",
                language=context.config.output_language,
                on_blog=uses_blog(context),
            )
        translation_guideline = await load_translation_guideline(context)
        paper_dir = context.papers_dir / source.source_id
        # Arbitrary PDF-URL sources have no arXiv HTML rendering.
        parse_pdf = request.parse_pdf or source.arxiv_html_id is None
        paper, code_retriever, citation_summarizer = await tools.read(
            paper_dir,
            source,
            request.repo_urls,
            parse_pdf,
            tracker,
            inputs=tools.inputs(request.kind),
            paper_author=request.paper_author,
        )
        # Before any writing: a figure that cannot be downloaded would be
        # written about and then dropped (or fail the publish step).
        paper, figure_notes = await servable_paper(paper, tools.figures)
        branch_id = paper_branch_id(paper, request.kind)
        github = context.config.resources.github
        published, lookup_notes = await find_published_post(
            context,
            slug=title_slug(paper.title, request.kind),
            branch_id=branch_id,
            category=(
                github.summary_category
                if request.kind == "summarize"
                else github.review_category
            ),
        )
        paper = _checked_metadata(context, paper, request, published)
        if request.kind == "summarize":
            document, degraded, verified = await _generate_summary(
                context, tools, paper, translation_guideline, tracker, published
            )
        else:
            document, degraded, verified = await _generate_review(
                context,
                tools,
                paper,
                citation_summarizer,
                code_retriever,
                translation_guideline,
                tracker,
                published,
            )
        if context.fresh:
            # The sections engine saves no stages: there is nothing to skip.
            figure_notes = [
                "--fresh has no effect on a review or summary (the sections "
                "engine saves no stages and recomputes every run)",
                *figure_notes,
            ]
        degraded += (
            figure_notes
            + lookup_notes
            + _text_only_notes(paper)
            + _unanalysed_figure_notes(paper)
            + _code_notes(paper)
            + _number_notes(paper, document)
        )
        # Keep only images that are real figures of this paper.
        document = figure_markers_to_images(document)
        document = drop_unknown_images(document, _figure_sources(paper))
        document = fill_image_alts(
            document,
            _figure_captions(paper),
            paper.title,
            korean=context.config.output_language == KOREAN,
        )
        publish_request = _build_publish_request(
            paper,
            paper_dir,
            document,
            request.kind,
            branch_id=branch_id,
            known_tags=set(context.require_blog_tags())
            | set(context.require_conventions().tags.controlled),
            controlled=set(context.require_conventions().tags.controlled),
            published=published,
        )
        publish_request.review_notes += degraded
        publish_request.review_notes += controlled_tag_notes(
            front_tags(document), context.require_conventions()
        )
        publish_request.link_sources = paper.link_sources(verified)
        outcome = await publish_artifact(
            context, publish_request, create_pr=request.create_pr
        )
        return outcome
    finally:
        if code_retriever is not None:
            await code_retriever.delete_index()
        source.close()


async def _generate_review(
    context: RunContext,
    tools: PaperTools,
    paper: Paper,
    citation_summarizer: Any,
    code_retriever: Any,
    translation_guideline: list[dict[str, Any]] | None,
    tracker: UsageTracker,
    published: BlogPost | None,
) -> tuple[str, list[str], tuple[str, ...]]:
    """The review post, its notes and the links its writer verified beyond
    the paper's sources."""
    github = context.config.resources.github
    # The review's prerequisite summaries (the reader builds the summarizer
    # for a review only).
    if citation_summarizer is None:
        raise RuntimeError("The review needs the citation summarizer.")
    review, notes = await tools.sections().review(
        paper,
        citation_summarizer=citation_summarizer,
        code_retriever=code_retriever,
        translation_guideline=translation_guideline,
        tracker=tracker,
    )
    meta = paper_post_meta(
        paper,
        github.review_category,
        context.require_conventions(),
        known_tags=context.require_blog_tags(),
        published=published,
    )
    document = format_review(github, paper, review, meta=meta)
    return document, notes, review.link_sources


async def _generate_summary(
    context: RunContext,
    tools: PaperTools,
    paper: Paper,
    translation_guideline: list[dict[str, Any]] | None,
    tracker: UsageTracker,
    published: BlogPost | None,
) -> tuple[str, list[str], tuple[str, ...]]:
    result, notes = await tools.sections().summary(
        paper, translation_guideline=translation_guideline, tracker=tracker
    )
    github = context.config.resources.github
    meta = paper_post_meta(
        paper,
        github.summary_category,
        context.require_conventions(),
        known_tags=context.require_blog_tags(),
        published=published,
    )
    return format_summary(github, paper, result, meta=meta), notes, ()


async def servable_paper(paper: Paper, figures: FigureCheck) -> tuple[Paper, list[str]]:
    """``paper`` without the remote figures that cannot be downloaded (arXiv
    HTML lists some it does not serve), from its figure list and its text's
    figure markers, and a note naming them: the writer then never writes
    from a figure the post cannot show (it reads its figures from the
    text's markers)."""
    remote = [str(f.path) for f in paper.figures if str(f.path).startswith("http")]
    broken = set(await figures.unservable(remote)) if remote else set()
    if not broken:
        return paper, []
    text = FIGURE_MARKER.sub(
        lambda m: "" if m.group("src") in broken else m.group(0), paper.content.text
    )
    paper = paper.model_copy(
        update={
            "figures": [f for f in paper.figures if str(f.path) not in broken],
            "content": paper.content.model_copy(update={"text": text}),
        }
    )
    return paper, [
        "Figures that cannot be downloaded were left out: " + ", ".join(sorted(broken))
    ]


def _figure_sources(paper: Paper) -> set[str]:
    """Every form a figure may take in the post: as extracted and its basename."""
    sources: set[str] = set()
    for fig in paper.figures:
        sources.add(str(fig.path))
        sources.add(Path(str(fig.path)).name)
    return sources


def _figure_captions(paper: Paper) -> dict[str, str]:
    captions: dict[str, str] = {}
    for fig in paper.figures:
        caption = fig.caption if fig.caption != "Refer to caption" else ""
        caption = caption or fig.analysis or ""  # arXiv's placeholder is no caption
        captions[str(fig.path)] = caption
        captions[Path(str(fig.path)).name] = caption
    return captions


def _checked_metadata(
    context: RunContext,
    paper: Paper,
    request: JobRequest,
    published: BlogPost | None,
) -> Paper:
    """``paper`` with the request's organisation (``--paper-author``), its
    front matter checked before any writing is paid for.

    Raises:
        PaperMetadataError: the paper's attributes break a blog rule no
            writing can change (no organisation, an unknown topic).
    """
    if request.paper_author:
        attributes = paper.attributes.model_copy(
            update={"affiliation": request.paper_author.strip()}
        )
        paper = paper.model_copy(update={"attributes": attributes})
    github = context.config.resources.github
    category = (
        github.summary_category
        if request.kind == "summarize"
        else github.review_category
    )
    spec = context.require_conventions()
    meta = paper_post_meta(
        paper,
        category,
        spec,
        known_tags=context.require_blog_tags(),
        published=published,
    )
    front = paper_front_matter(paper, category, meta, subtitle="-")
    kind: Literal["review", "summarize"] = (
        "summarize" if request.kind == "summarize" else "review"
    )
    if errors := paper_metadata_errors(front, spec, kind):
        raise PaperMetadataError(
            "The paper's metadata breaks the blog's rules before any writing: "
            + "; ".join(errors)
        )
    return paper


def _text_only_notes(paper: Paper) -> list[str]:
    """The paper's source downgrades (HTML rendering to PDF) and a note when
    PDF layout parsing failed and the post was written from the PDF's text
    layer alone."""
    notes = list(paper.content.notes)
    if paper.content.text_only:
        notes.append("PDF parsed as text only; figures and tables unavailable.")
    return notes


def _unanalysed_figure_notes(paper: Paper) -> list[str]:
    """A note when figure analysis gave up on some figures (they were written
    about from their captions only)."""
    count = sum(fig.analysis is None for fig in paper.figures)
    if not count:
        return []
    return [f"{count} figure(s) were not analysed (captions only): check them."]


def _code_notes(paper: Paper) -> list[str]:
    """A note when the user gave a repository but code analysis produced
    nothing (it degrades to "no codebase" instead of failing the run)."""
    if paper.repo_urls and not paper.codebase_summary:
        return [
            "Code analysis of the given repository failed or found no Python "
            "files; the post was written without it."
        ]
    return []


def _number_notes(paper: Paper, document: str) -> list[str]:
    """Table numbers the paper never states (an invented or mistyped value
    is the defect; a derived one is fine but worth a look)."""
    missing = unsourced_table_numbers(document, paper.content.text)
    if not missing:
        return []
    return [
        "Table values not found in the paper (check each is copied or derived "
        f"correctly): {', '.join(missing)}"
    ]


def _tag_notes(paper: Paper, document: str, controlled: set[str]) -> list[str]:
    """Specific tags whose phrase or acronym the paper itself never uses: a
    likely mis-tag worth a reviewer's look (checked against the paper, not
    the translated post). A controlled tag names the blog's topic area
    (``Agentic-AI``), which a paper need not spell out."""
    tags = [t for t in front_tags(document) if t not in controlled]
    return [
        f"Tag '{tag}' (or its acronym) does not appear in the paper; check it fits."
        for tag in unsupported_tags(tags, paper.content.text)
    ]


def front_tags(document: str) -> list[str]:
    front, _, _ = split_front_matter(document)
    return [str(t) for t in (front or {}).get("tags") or []]


def _new_tags(document: str, known_tags: set[str]) -> list[str]:
    return [t for t in front_tags(document) if t not in known_tags]


def _build_publish_request(
    paper: Paper,
    paper_dir: Path,
    document: str,
    kind: str,
    *,
    branch_id: str,
    known_tags: set[str],
    controlled: set[str],
    published: BlogPost | None,
) -> PublishRequest:
    label = "summary" if kind == "summarize" else "review"
    pr_body = build_pr_body(
        kind=f"paper {label}",
        title=paper.title,
        fields={
            "Paper ID": paper.arxiv_id,
            "PDF URL": str(paper.pdf_url),
            "PDF Parsing": "enabled" if paper.is_pdf_parsed else "disabled",
            "Characters": f"{len(document):,}",
            "Repositories": ", ".join(str(r) for r in paper.repo_urls),
            # Tags not used by any post yet: confirm they are worth creating.
            "New tags": ", ".join(_new_tags(document, known_tags)),
        },
    )
    return PublishRequest(
        title=paper.title,
        markdown=document,
        work_dir=paper_dir,
        branch_id=branch_id,
        pr_title=f"Paper {label.capitalize()}: {paper.title}",
        pr_body=pr_body,
        commit_message=f"feat: add paper {label} for '{paper.title}'",
        kind="summarize" if kind == "summarize" else "review",
        review_notes=_tag_notes(paper, document, controlled),
        published_path=published.path if published else None,
    )


def paper_branch_id(paper: Paper, kind: str) -> str:
    """Version-free id: a new arXiv version (or title) updates the same
    branch, pull request and post."""
    label = "summary" if kind == "summarize" else "review"
    return f"{label}-{re.sub(r'v\d+$', '', paper.arxiv_id)}"
