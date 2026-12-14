"""The blog's post conventions (categories, covers, tags, forbidden keys).

The governing file is your blog's ``_data/post_conventions.yml``; the same
rules can drive the blog's own lint, so a generated post and a hand-written one
answer to one list. ``assets/post_conventions.yml`` is the reference spec (the
reference blog's file, the example to copy into a new blog), used for tests
and runs without GitHub and read by an adapter
(:mod:`scholar_lens.adapters.conventions_file`). At run time the blog's
base-branch file is read when the GitHub integration is configured, and the
run's conventions are passed to whatever needs them (the domain reads no
file).

A few generator-side limits are not (yet) in the blog file; they default here
and are read from the spec when the blog adds them.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from scholar_lens.domain.markdown.front_matter import split_front_matter_text

CANONICAL_PATH = "_data/post_conventions.yml"


def primary_subtag(tag: str) -> str:
    """The language of a ``lang`` tag, lowercase: "en" for "en-US" or
    "en_us", "zh" for "zh-Hant-TW"."""
    return tag.strip().replace("_", "-").split("-", 1)[0].lower()


# The ISO 639-1 code of an ``output_language`` name, for the check that posts
# are written in the blog's site language (a name not listed is not checked).
LANGUAGE_CODES: dict[str, str] = {
    "Arabic": "ar",
    "Chinese": "zh",
    "Dutch": "nl",
    "English": "en",
    "French": "fr",
    "German": "de",
    "Hindi": "hi",
    "Indonesian": "id",
    "Italian": "it",
    "Japanese": "ja",
    "Korean": "ko",
    "Polish": "pl",
    "Portuguese": "pt",
    "Russian": "ru",
    "Spanish": "es",
    "Thai": "th",
    "Turkish": "tr",
    "Vietnamese": "vi",
}
DEFAULT_COVER = "/assets/images/default.jpg"
# Specific (non-controlled) tags a generated post carries: short and reusable.
GENERATED_SPECIFIC_TAGS = 5
# Parallel reads of the blog's posts when collecting their front matter.


class TypeSpec(BaseModel):
    """A ``categories[0]`` value. ``paper`` posts must name ``paper_author``;
    ``title_suffix`` is what the blog's ``<title>`` adds after the title on a
    post in that language ("논문 리뷰")."""

    model_config = ConfigDict(extra="ignore")
    paper: bool = False
    cover: str | None = None
    title_suffix: dict[str, str] = Field(default_factory=dict)


class TagSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    controlled: list[str]
    lowercase_words: list[str] = Field(default_factory=list)
    aliases: dict[str, str] = Field(default_factory=dict)
    # Limits (optional in the blog file). The validator enforces max_specific
    # and only warns past max_controlled; generated posts carry fewer
    # specific tags (GENERATED_SPECIFIC_TAGS).
    max_specific: int = 10
    max_controlled: int = 3

    @field_validator("lowercase_words", mode="before")
    @classmethod
    def _unbool(cls, value: Any) -> Any:
        # YAML 1.1 (PyYAML, Ruby Psych) reads a bare `on` as true; the list
        # means the word, so map the boolean back.
        if isinstance(value, list):
            return ["on" if v is True else "off" if v is False else v for v in value]
        return value


class MathSpec(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # The macros _includes/head.html defines for MathJax on top of the
    # standard set (the blog's test keeps the two lists equal).
    defined_macros: list[str] = Field(default_factory=list)


class PostConventions(BaseModel):
    model_config = ConfigDict(extra="ignore")

    types: dict[str, TypeSpec]
    topics: dict[str, str | None]
    forbidden_keys: list[str] = Field(default_factory=list)
    tags: TagSpec
    math: MathSpec = Field(default_factory=MathSpec)
    # Titles longer than this need a shorter ``seo_title``.
    seo_title_max_length: int = 70
    # A ``seo_title`` shorter than this names the paper and nothing else.
    seo_title_min_length: int = 12
    # The ``lang`` values, the site's language first (a post without
    # ``lang`` is in it); a translation is one post in each.
    languages: list[str] = Field(min_length=1)

    @property
    def site_language(self) -> str:
        """The ``lang`` of a post that sets none: the first of ``languages``."""
        return self.languages[0]

    def language_problem(self, output_language: str) -> str:
        """Why posts in ``output_language`` (the configured name, "Korean")
        do not fit the blog ("" when they do, or when the name has no known
        code): its site language is another, so the validator would judge
        every post as written in that one. Languages compare by primary
        subtag ("en" matches a site language "en-US")."""
        code = LANGUAGE_CODES.get(output_language)
        if code is None and primary_subtag(output_language) in LANGUAGE_CODES.values():
            code = primary_subtag(output_language)  # a tag kept as written, "zh-TW"
        if code is None or code == primary_subtag(self.site_language):
            return ""
        return (
            f"'{output_language}' ({code}) is not the blog's site language "
            f"'{self.site_language}', the first of its post conventions' "
            "languages. Set output_language to the site's language, or list "
            f"'{code}' first in the blog's _data/post_conventions.yml."
        )

    @property
    def translation_suffixes(self) -> tuple[str, ...]:
        """The slug endings of a translation: ``-<lang>`` for each language
        after the site's (``-en``)."""
        return tuple(f"-{lang}" for lang in self.languages[1:])

    def translation_slug(self, translation_id: str, lang: str | None) -> str:
        """The slug (after the date) of the post in ``lang`` of a
        translation pair: the id in the site's language, ``<id>-<lang>`` in
        another of ``languages``. ``lang`` and the file suffix are the
        spec's values exactly (``en-US`` gives ``-en-US``), as a post's
        ``lang`` must be one of them; only "which language is this"
        questions compare primary subtags (:func:`primary_subtag`)."""
        if lang and lang in self.languages[1:]:
            return f"{translation_id}-{lang}"
        return translation_id

    def page_title(self, title: str, category_type: str, lang: str | None) -> str:
        """The ``<title>`` the blog gives a post titled ``title`` (or by its
        ``seo_title``): with its type's ``title_suffix`` for ``lang``, a post
        without one being in the site's language, the first of ``languages``."""
        spec = self.types.get(category_type)
        suffix = spec.title_suffix.get(lang or self.site_language) if spec else None
        return f"{title} {suffix}" if suffix else title

    def title_room(
        self, category_type: str | None = None, lang: str | None = None
    ) -> int:
        """How long a title (or ``seo_title``) may be: ``seo_title_max_length``
        less its type's suffix for ``lang``; with no type, less the longest
        suffix any type adds, so the room fits every post."""
        if category_type is not None:
            suffix = len(self.page_title("", category_type, lang))
        else:
            suffix = max(
                (len(self.page_title("", t, lang)) for t in self.types), default=0
            )
        return self.seo_title_max_length - suffix

    def seo_title_too_thin(self, seo_title: str) -> bool:
        """Whether ``seo_title`` is too short to describe the post: under
        ``seo_title_min_length`` (a bare paper name, "GEPA")."""
        return len(" ".join(seo_title.split())) < self.seo_title_min_length

    def is_paper_type(self, category_type: str) -> bool:
        spec = self.types.get(category_type)
        return bool(spec and spec.paper)

    def type_problem(self, category_type: str, *, paper: bool, artifact: str) -> str:
        """Why ``category_type`` cannot label an artifact ("" when it can):
        not one of the blog's types, or a paper type for a guide (or the
        reverse). The publish check rejects the same."""
        if category_type not in self.types:
            return f"unknown type '{category_type}' (types: {', '.join(self.types)})"
        if self.is_paper_type(category_type) != paper:
            return f"type '{category_type}' does not fit a {artifact}"
        return ""

    def cover_for(self, category_type: str, topic: str) -> str:
        """The type's own cover, else the topic's, else the site default."""
        type_spec = self.types.get(category_type)
        if type_spec and type_spec.cover:
            return type_spec.cover
        return self.topics.get(topic) or DEFAULT_COVER

    @classmethod
    def from_yaml(cls, text: str) -> PostConventions:
        data: Any = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError("post conventions must be a YAML mapping")
        return cls.model_validate(data)


class BlogPost(BaseModel):
    """What a new post must agree with in one of the blog's posts: its
    tags (reused), its description (unique site-wide), its translation
    pairing, and the ``date`` and ``categories`` (its URL) a regenerated
    version of it keeps."""

    model_config = ConfigDict(frozen=True)
    path: str
    tags: list[str] = Field(default_factory=list)
    description: str | None = None
    lang: str | None = None
    translation_id: str | None = None
    # In UTC, the time zone the blog builds in (_config.yml).
    date: datetime | None = None
    categories: list[str] = Field(default_factory=list)

    @property
    def topic(self) -> str | None:
        """``categories[1]``, the post's topic."""
        return self.categories[1] if len(self.categories) > 1 else None


def _utc_date(value: Any) -> datetime | None:
    """A front-matter ``date`` as YAML reads it (a datetime, a date or a
    string) in UTC; a time without an offset is UTC already."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime(value.year, value.month, value.day)
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def parse_blog_post(path: str, text: str) -> BlogPost:
    front, _ = split_front_matter_text(text)
    try:
        data = yaml.safe_load(front[4:-5]) if front else None
    except yaml.YAMLError:
        data = None
    if not isinstance(data, dict):
        return BlogPost(path=path)
    tags = data.get("tags")
    categories = data.get("categories")

    def text_value(key: str) -> str | None:
        value = data.get(key)
        return None if value is None else str(value)

    return BlogPost(
        path=path,
        tags=[str(t) for t in tags] if isinstance(tags, list) else [],
        description=text_value("description"),
        lang=text_value("lang"),
        translation_id=text_value("translation_id"),
        date=_utc_date(data.get("date")),
        categories=(
            [str(c) for c in categories] if isinstance(categories, list) else []
        ),
    )


def tag_counts(posts: list[BlogPost]) -> dict[str, int]:
    """Every tag the posts use with its post count, most used first."""
    counts: dict[str, int] = {}
    for post in posts:
        for tag in post.tags:
            counts[tag] = counts.get(tag, 0) + 1
    return {t: counts[t] for t in sorted(counts, key=lambda t: (-counts[t], t))}
