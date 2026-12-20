"""Types shared by the publisher and the blog branch sync (no I/O)."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from scholar_lens.domain.constants import LocalPaths, S3Paths
from scholar_lens.domain.markdown.front_matter import split_front_matter_text
from scholar_lens.domain.markdown.links import LinkSources, verify_links
from scholar_lens.domain.post_names import (
    post_slug,
    title_slug,
)
from scholar_lens.domain.text import clip
from scholar_lens.domain.validation import ArtifactKind

# Blog image convention: one flat folder, referenced by absolute path.
BLOG_IMAGES_DIR = "assets/images"
# An image a post shows: any reference into the blog's image folder.
BLOG_IMAGE_REF = re.compile(rf"/{re.escape(BLOG_IMAGES_DIR)}/([^\s)\"'<>?#]+)")
# A post that was not published is kept as ``<slug>.rejected.md``; why
# follows its text in a comment that opens with this line.
REJECTED_SUFFIX = ".rejected.md"
VIOLATIONS_OPENING = "<!-- violations\n"
# The saved publish request of ``<name>.md`` is ``<name>.request.json``.
REQUEST_SUFFIX = ".request.json"
# In S3, next to a post that is not in the posts folder (a draft or a
# rejected post): its localized images, under ``<this>/<slug>/``.
OWN_IMAGES_DIRNAME = "blog-images"
# Scratch folder (inside the artifact's work_dir) holding the localized images
# that are uploaded to S3 and committed to the blog, one sub-folder per post
# slug: a paper's summary and review share the work_dir.
_STAGED_IMAGES_DIRNAME = "blog-images"


# Trailer on every commit this tool makes on the blog: what tells its commits
# from a person's, who may commit under the same name and email.
GENERATED_TRAILER = "Scholar-Lens-Artifact"
# The headline of a commit made before the trailer existed (the use cases'
# ``commit_message``: "feat: add paper review for '<title>'", "feat: add
# technical guide for '<topic>'", "feat: add paper survey '<title>'"; until
# 2026-06 "feat: Add paper review for '<title>'").
_LEGACY_GENERATED_HEADLINE = re.compile(
    r"^feat: [Aa]dd (?:paper (?:review|summary) for|technical guide for|paper survey)"
    r" '.+'$"
)


def generated_commit_message(message: str, branch_id: str) -> str:
    """``message`` with the trailer that marks a commit as this tool's."""
    return f"{message.rstrip()}\n\n{GENERATED_TRAILER}: {branch_id}\n"


def has_generated_trailer(message: str) -> bool:
    """Whether a commit message carries this tool's trailer."""
    return any(
        line.startswith(f"{GENERATED_TRAILER}:") for line in message.splitlines()
    )


def is_generated_message(message: str) -> bool:
    """Whether a commit message is one this tool wrote: it carries the
    trailer, or it predates the trailer and is exactly a generated headline."""
    if has_generated_trailer(message):
        return True
    lines = message.strip().splitlines()
    return len(lines) == 1 and bool(_LEGACY_GENERATED_HEADLINE.match(lines[0]))


class PublishError(Exception):
    """Publishing to the blog repository failed."""


@dataclass
class PublishRequest:
    """Everything needed to publish one artifact."""

    title: str
    markdown: str
    work_dir: Path
    branch_id: str
    pr_title: str
    pr_body: str
    commit_message: str
    # Artifact kind the post is validated as ("review", "summarize", "guide",
    # "survey").
    kind: ArtifactKind = "review"
    # Pipeline-side findings for the reviewer (e.g. a tag the paper never
    # mentions); shown in the PR checklist with the validator's warnings.
    review_notes: list[str] = field(default_factory=list)
    # Problems the post may not be published with as is (a check that did
    # not run, a claim check that objects to most of a section); listed
    # first in the PR body, under "Blocking".
    blocking: list[str] = field(default_factory=list)
    # (rule, passage) of the writing-rule hits ``review_notes`` already
    # report (a section's note): the publisher's check of the whole body
    # leaves them out (:func:`~scholar_lens.domain.markdown.lint.writing_notes`).
    noted_rules: list[tuple[str, str]] = field(default_factory=list)
    # Filled by Publisher.publish: non-blocking post-validation findings, shown
    # as a checklist in the PR body.
    validation_warnings: list[str] = field(default_factory=list)
    # The blog's post this one replaces (``_posts/<date>-<slug>.md``, see
    # Publisher.find_published): the post keeps that file name, URL and image
    # names.
    published_path: str | None = None
    # The post file's name without ``.md`` once a publish named it (set by
    # Publisher.publish): a later ``publish`` of the saved post keeps it.
    post_name: str | None = None
    # What the post may link (its sources, see :func:`verify_post_links`),
    # set by every generating run. None for a saved post published again:
    # its links were checked when it was written, and edits since are the
    # user's.
    link_sources: LinkSources | None = None
    # Set for a run that opens no PR (``--no-pr``): its S3 copy goes to its
    # own draft folder (:func:`s3_post_folder`), never over a published
    # post's. Not saved with the request: each publish decides it again.
    draft_id: str | None = None

    @property
    def slug(self) -> str:
        """Post slug: the replaced post's, else the title's."""
        if self.published_path:
            return post_slug(Path(self.published_path).stem)
        return title_slug(self.title, self.kind)

    @property
    def staged_images_dir(self) -> Path:
        """This post's localized images; a rerun replaces only these."""
        return self.work_dir / _STAGED_IMAGES_DIRNAME / self.slug

    def pr_body_with_checklist(
        self, extra_notes: Sequence[str] = (), *, max_chars: int | None = None
    ) -> str:
        """The PR body with its checklist: the publisher's ``extra_notes``
        (the post it replaces, hand edits to carry over) first, as only the
        PR shows them; then the validator and review notes, which the run's
        result lists too. ``max_chars`` (default :data:`PR_BODY_MAX_CHARS`)
        is the room the checklist is cut to."""
        return with_review_checklist(
            self.pr_body,
            [*extra_notes, *self.validation_warnings],
            blocking=self.blocking,
            max_chars=PR_BODY_MAX_CHARS if max_chars is None else max_chars,
        )


def verify_post_links(markdown: str, sources: LinkSources) -> tuple[str, list[str]]:
    """``markdown`` (front matter and body) with every body link to a
    target ``sources`` do not allow reduced to its text
    (:func:`verify_links`), and a run note naming the removed targets
    (none when nothing was removed). Every kind of post publishes through
    this one check."""
    front, body = split_front_matter_text(markdown)
    body, removed = verify_links(body, sources)
    if not removed:
        return markdown, []
    return f"{front}{body}", [
        f"Unlinked {len(removed)} link(s) to targets that are not among the "
        "post's sources (kept as text): " + ", ".join(removed)
    ]


# GitHub refuses a pull request body over 65,536 characters; the checklist is
# cut to stay under it with room for GitHub's own additions.
PR_BODY_MAX_CHARS = 60_000
# The most of one item a PR body shows (the run's result keeps it whole under
# ``warnings``): the published guides' longest items ran to 2,000 characters.
CHECKLIST_ITEM_MAX_CHARS = 300
BLOCKING_HEADING = "### Blocking"


def with_review_checklist(
    body: str,
    warnings: Sequence[str],
    *,
    blocking: Sequence[str] = (),
    max_chars: int = PR_BODY_MAX_CHARS,
) -> str:
    """Append the blocking problems, then the post-validation warnings, to a
    PR body as unchecked items, each once and cut to
    :data:`CHECKLIST_ITEM_MAX_CHARS` (marked with "…"; the run's result keeps
    each whole): a note built from an error message is redacted where it is
    built (:func:`public_text`); the others quote the post and its sources.
    Warnings that would take the body past ``max_chars`` are left out and
    counted, later ones first; blocking problems never are."""
    parts = [body]
    if blocking := _shown(blocking):
        items = "\n".join(f"- [ ] {b}" for b in blocking)
        parts.append(
            f"{BLOCKING_HEADING}\nDo not merge before each of these is resolved:\n"
            + items
        )
    if warnings := _shown(warnings):
        head = "### Review checklist\n"
        room = max_chars - len("\n\n".join(parts)) - len(head) - 200
        shown: list[str] = []
        for w in warnings:
            item = f"- [ ] {w}"
            if len(item) + 1 > room:
                continue  # a shorter later item may still fit
            shown.append(item)
            room -= len(item) + 1
        if left := len(warnings) - len(shown):
            shown.append(
                f"- [ ] {left} more item(s) not shown (GitHub's size limit for a "
                "PR body); the run's result lists its validation and review "
                "notes under `warnings`."
            )
        parts.append(head + "\n".join(shown))
    return "\n\n".join(parts)


# The part of a PR body this tool writes sits between these markers; a
# rerun replaces only that part, so text a person adds before or after it
# (a "Hand fixes" section) stays. GitHub does not render HTML comments.
PR_BODY_BEGIN = "<!-- scholar-lens:begin -->"
PR_BODY_END = "<!-- scholar-lens:end -->"
# Heads the whole earlier body of a PR opened before the markers existed: it
# cannot be told apart from what a person added, so a rerun keeps all of it.
PREVIOUS_DESCRIPTION = (
    "**Previous description** (written before this PR's generated part was "
    "marked; kept as it was, delete what is outdated):"
)
# The generated part always gets at least this much room, however long the
# kept text is; the kept text is then cut to fit.
_MIN_GENERATED_CHARS = 20_000
_KEPT_TEXT_CUT = (
    "\n\n*(The rest of the earlier description was cut to keep the body under "
    "GitHub's size limit for a PR body.)*\n"
)
_CHECK_ITEM = re.compile(r"^- \[([ xX])\] ")


def _checklist_items(lines: list[str]) -> Iterator[tuple[int, int, bool]]:
    """``(first line, end line, ticked)`` of each ``- [ ]`` item in
    ``lines``: an item runs until the next item, a blank line or a heading."""
    i = 0
    while i < len(lines):
        match = _CHECK_ITEM.match(lines[i])
        if match is None:
            i += 1
            continue
        end = i + 1
        while (
            end < len(lines)
            and lines[end].strip()
            and not _CHECK_ITEM.match(lines[end])
            and not lines[end].startswith("#")
        ):
            end += 1
        yield i, end, match.group(1) != " "
        i = end


def _item_text(lines: list[str], start: int, end: int) -> str:
    return "\n".join([lines[start][len("- [ ] ") :], *lines[start + 1 : end]]).rstrip()


def _ticked_items(text: str) -> frozenset[str]:
    lines = text.splitlines()
    return frozenset(
        _item_text(lines, start, end)
        for start, end, ticked in _checklist_items(lines)
        if ticked
    )


def _with_ticks(text: str, ticked: frozenset[str]) -> str:
    """``text`` with the unticked items whose text is in ``ticked`` ticked,
    except under "### Blocking": a rerun that finds a blocking problem again
    shows it open, whatever a person ticked before."""
    lines = text.split("\n")
    blocking = _blocking_lines(lines)
    for start, end, is_ticked in list(_checklist_items(lines)):
        if start in blocking or is_ticked:
            continue
        if _item_text(lines, start, end) in ticked:
            lines[start] = "- [x] " + lines[start][len("- [ ] ") :]
    return "\n".join(lines)


def _blocking_lines(lines: list[str]) -> set[int]:
    """The indexes of the lines under a "### Blocking" heading."""
    inside, out = False, set()
    for i, line in enumerate(lines):
        if line.startswith("#"):
            inside = line.strip() == BLOCKING_HEADING
        elif inside:
            out.add(i)
    return out


@dataclass(frozen=True)
class KeptPrText:
    """What a rerun keeps of a PR's current body: the text around the
    generated part, and the checklist items a person ticked there.

    * A body with one marked part (:data:`PR_BODY_BEGIN` …
      :data:`PR_BODY_END`): the text before and after it, as it is.
    * A body without the markers (a PR opened before them), or with broken
      ones: the tool's text cannot be told apart from a person's, so the
      whole old body is kept below the new part, under
      :data:`PREVIOUS_DESCRIPTION` (markers left in it are dropped, so the
      next rerun finds exactly one marked part).

    Ticks carry over to the new part's items whose text is unchanged.
    """

    before: str = ""
    after: str = ""
    ticked: frozenset[str] = frozenset()

    @classmethod
    def of(cls, body: str | None) -> KeptPrText:
        # GitHub's web editor saves CRLF line ends.
        old = (body or "").replace("\r\n", "\n")
        if not old.strip():
            return cls()
        if (
            old.count(PR_BODY_BEGIN) == 1
            and old.count(PR_BODY_END) == 1
            and old.index(PR_BODY_BEGIN) < old.index(PR_BODY_END)
        ):
            before, rest = old.split(PR_BODY_BEGIN, 1)
            span, after = rest.split(PR_BODY_END, 1)
            return cls(before, after, _ticked_items(span))
        previous = old.replace(PR_BODY_BEGIN, "").replace(PR_BODY_END, "").strip("\n")
        return cls(
            "", f"\n\n{PREVIOUS_DESCRIPTION}\n\n{previous}\n", _ticked_items(old)
        )

    @property
    def room(self) -> int:
        """The room left for the generated part (the checklist's cut)."""
        markers = len(PR_BODY_BEGIN) + len(PR_BODY_END) + 2
        left = PR_BODY_MAX_CHARS - len(self.before) - len(self.after) - markers
        return max(left, _MIN_GENERATED_CHARS)

    def body(self, generated: str) -> str:
        """The new PR body: the kept text around ``generated`` (marked, the
        kept ticks applied). The whole body stays within
        :data:`PR_BODY_MAX_CHARS`: when the kept text leaves too little
        room, its end is cut (and says so)."""
        span = f"{PR_BODY_BEGIN}\n{_with_ticks(generated, self.ticked)}\n{PR_BODY_END}"
        before, after = self.before, self.after
        limit = PR_BODY_MAX_CHARS - len(span)
        if len(before) + len(after) > limit:
            room = max(0, limit - len(_KEPT_TEXT_CUT))
            before = _cut_at_paragraph(before, room)
            after = _cut_at_paragraph(after, room - len(before)) + _KEPT_TEXT_CUT
        return f"{before}{span}{after}"


_FENCE_CLOSE = "\n```"


def _cut_at_paragraph(text: str, limit: int) -> str:
    """``text`` within ``limit`` characters, whole when it fits: cut at the
    last blank line in its second half, else at the limit, and a code block
    left open closed."""
    if len(text) <= limit:
        return text
    head = text[: max(0, limit - len(_FENCE_CLOSE))]
    cut = head.rfind("\n\n")
    head = head[:cut] if cut >= len(head) // 2 else head
    # A blank line inside a code block is a cut point too: close the block so
    # what follows is not rendered as code.
    return head + _FENCE_CLOSE if head.count("```") % 2 else head


def s3_post_folder(s3_prefix: str, draft_id: str | None = None) -> str:
    """The S3 folder of a run's post and its saved request:
    ``<prefix>/posts``, or for a run that opens no PR (``draft_id`` set)
    its own ``<prefix>/posts/drafts/<draft_id>``, so an evaluation rerun
    never replaces the copy of a published post (which ``publish s3://…``
    would then propose again)."""
    parts = [s3_prefix.strip("/"), S3Paths.POSTS.value]
    if draft_id:
        parts += [S3Paths.DRAFTS.value, draft_id]
    return "/".join(part for part in parts if part)


def s3_rejected_folder(s3_prefix: str) -> str:
    """The S3 folder of the rejected posts and their requests."""
    return "/".join(p for p in (s3_prefix.strip("/"), S3Paths.REJECTED.value) if p)


def s3_images_folder(s3_prefix: str, post_folder: str, slug: str) -> str:
    """Where the localized images of a post in the S3 folder ``post_folder``
    are: the blog's flat ``<prefix>/assets/images`` for a post in the posts
    folder (the copy of what the blog gets), else the post's own
    ``<post_folder>/blog-images/<slug>`` (a draft or a rejected post)."""
    if post_folder.strip("/") == s3_post_folder(s3_prefix):
        return "/".join(p for p in (s3_prefix.strip("/"), BLOG_IMAGES_DIR) if p)
    return f"{post_folder.strip('/')}/{OWN_IMAGES_DIRNAME}/{slug}"


# A post file's name without ``.md``: the publish date, then a lowercase
# ASCII slug. Older slugs kept single dots ("gemini-2.5--pushing-…"), so a
# dot between two slug characters is allowed; nothing else (no "/", "..").
POST_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9](?:[a-z0-9-]|\.(?=[a-z0-9]))*$")


def _shown(items: Sequence[str]) -> list[str]:
    """``items`` as a checklist shows them: each cut to
    :data:`CHECKLIST_ITEM_MAX_CHARS`, its @-names quieted, then each once."""
    return list(
        dict.fromkeys(_quiet_mentions(clip(i, CHECKLIST_ITEM_MAX_CHARS)) for i in items)
    )


# "@name" or "@org/team" outside inline code: GitHub notifies that account
# or team when the PR body is saved (a quoted decorator "@app.get", a
# package "@types/node"). An e-mail address ("a@b.io") is no mention. A
# backtick before it is no guard: a paired one opens a code span, which is
# skipped whole, and an unpaired one (a cut inside a span) is plain text.
_MENTION = re.compile(
    r"(?<![\w@./])@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:[./][\w.-]*\w)?"
)
_BACKTICK_RUN = re.compile(r"`+")
_BARE_BACKTICK = re.compile(r"(?<!\\)`")


def _quiet_mentions(text: str) -> str:
    """``text`` with each @-name outside inline code put in inline code,
    where GitHub notifies no one. A backtick outside every code span (one
    a cut left unpaired) is escaped, so it opens no span with the quoting."""

    def quiet(plain: str) -> str:
        plain = _BARE_BACKTICK.sub(r"\\`", plain)
        return _MENTION.sub(lambda m: f"`{m.group(0)}`", plain)

    out, end = [], 0
    for start, stop in _code_spans(text):
        out.append(quiet(text[end:start]))
        out.append(text[start:stop])
        end = stop
    out.append(quiet(text[end:]))
    return "".join(out)


def _code_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each CommonMark code span of ``text``: a backtick run
    up to the next run of the same length (across shorter or longer runs and
    line breaks); a run with no such closer is a literal."""
    runs = list(_BACKTICK_RUN.finditer(text))
    spans, i = [], 0
    while i < len(runs):
        width = len(runs[i].group(0))
        close = next(
            (j for j in range(i + 1, len(runs)) if len(runs[j].group(0)) == width),
            None,
        )
        if close is None:
            i += 1
            continue
        spans.append((runs[i].start(), runs[close].end()))
        i = close + 1
    return spans


def is_post_file(path: str) -> bool:
    """A post directly in the blog's ``_posts/`` folder (the only place this
    tool writes posts)."""
    posts = LocalPaths.POSTS_DIR.value
    return (
        path.startswith(f"{posts}/") and path.count("/") == 1 and path.endswith(".md")
    )


def request_name(markdown_name: str) -> str:
    """The saved publish request's name (a file or S3 key) next to the post
    ``markdown_name`` (``x.md`` or ``x.rejected.md``)."""
    return markdown_name.removesuffix(".md") + REQUEST_SUFFIX


def without_violations(markdown: str) -> str:
    """A rejected post's text without the violations comment the publisher
    appended (any other text unchanged)."""
    at = markdown.rfind("\n\n" + VIOLATIONS_OPENING)
    if at == -1 or not markdown.rstrip().endswith("-->"):
        return markdown
    return markdown[:at].rstrip("\n") + "\n"


class SavedPublishRequest(BaseModel):
    """A :class:`PublishRequest` without the post's text, saved as JSON next
    to the saved or rejected post (and in S3): ``scholar-lens publish``
    reads it back to check the (possibly edited) post again and open its PR
    on the same branch. A field this version does not know fails loudly; a
    missing optional field takes its default."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    title: str
    # Where the run kept the post's files (a Batch run's is gone: publish
    # then uses a local directory of the same name).
    work_dir: str
    branch_id: str
    pr_title: str
    pr_body: str
    commit_message: str
    kind: ArtifactKind = "review"
    review_notes: list[str] = Field(default_factory=list)
    blocking: list[str] = Field(default_factory=list)
    noted_rules: list[tuple[str, str]] = Field(default_factory=list)
    published_path: str | None = None
    post_name: str | None = None

    @field_validator("post_name")
    @classmethod
    def _post_name(cls, value: str | None) -> str | None:
        if value is not None and not POST_NAME.match(value):
            raise ValueError(f"not a post file name (YYYY-MM-DD-<slug>): {value!r}")
        return value

    @field_validator("published_path")
    @classmethod
    def _published_path(cls, value: str | None) -> str | None:
        if value is not None and not (
            is_post_file(value) and POST_NAME.match(Path(value).stem)
        ):
            raise ValueError(
                f"not a post in {LocalPaths.POSTS_DIR.value}/ "
                f"(YYYY-MM-DD-<slug>.md): {value!r}"
            )
        return value

    @classmethod
    def of(cls, request: PublishRequest) -> SavedPublishRequest:
        """``request`` without its text (and its validation warnings, which
        a publish computes again)."""
        return cls(
            title=request.title,
            work_dir=str(request.work_dir),
            branch_id=request.branch_id,
            pr_title=request.pr_title,
            pr_body=request.pr_body,
            commit_message=request.commit_message,
            kind=request.kind,
            review_notes=list(request.review_notes),
            blocking=list(request.blocking),
            noted_rules=list(request.noted_rules),
            published_path=request.published_path,
            post_name=request.post_name,
        )

    def request(self, markdown: str, work_dir: Path) -> PublishRequest:
        """The publish request of ``markdown``, its files in ``work_dir``."""
        return PublishRequest(
            title=self.title,
            markdown=markdown,
            work_dir=work_dir,
            branch_id=self.branch_id,
            pr_title=self.pr_title,
            pr_body=self.pr_body,
            commit_message=self.commit_message,
            kind=self.kind,
            review_notes=list(self.review_notes),
            blocking=list(self.blocking),
            noted_rules=list(self.noted_rules),
            published_path=self.published_path,
            post_name=self.post_name,
        )


# Footer shared by every auto-generated blog PR body.
_PR_FOOTER = "This pull request was automatically generated by the Scholar-Lens system."


def build_pr_body(
    *,
    kind: str,
    title: str,
    fields: dict[str, str],
) -> str:
    """Build a consistent blog-PR description across all artifact types.

    ``kind`` is the human label ("paper review" / "paper summary" / "technical
    guide"); ``fields`` are the artifact-specific metadata rows (rendered as
    ``- **Key**: value``), in insertion order. Empty-valued fields are skipped so
    each artifact only shows what's relevant, while the header/footer stay
    identical; the review checklist is added at publish time."""
    header = f"This PR adds an AI-generated {kind}: **{title}**"
    rows = "\n".join(f"- **{k}**: {v}" for k, v in fields.items() if v)
    return f"{header}\n\n{rows}\n\n{_PR_FOOTER}"
