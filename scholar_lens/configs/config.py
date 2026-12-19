import logging
import os
import re
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    EmailStr,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from scholar_lens.adapters.aws.environment import is_running_in_aws
from scholar_lens.domain.constants import EmbeddingModelId, LanguageModelId
from scholar_lens.domain.conventions import LANGUAGE_CODES, primary_subtag
from scholar_lens.domain.jobs import validation_summary
from scholar_lens.domain.model_registry import FAMILY_EQUIVALENTS

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).parent / "config.yaml"
CONFIG_PATH_ENV = "SCHOLAR_LENS_CONFIG"

# Effort level for adaptive-thinking models (e.g. Opus 4.8, Opus 5.5). Lower
# effort means shorter reasoning traces — faster and cheaper. Ignored by legacy
# thinking models, which use a fixed token budget instead.
ThinkingEffort = Literal["low", "medium", "high", "xhigh", "max"]
# A host name or a host pattern ("*.example.com"), not a URL or a path.
_LABEL = r"(?:[*?]|[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)"
_EXCLUDED_DOMAIN = re.compile(rf"{_LABEL}(?:\.{_LABEL})+")
# Web search backends for guide research, in the default order.
SearchBackend = Literal["agentcore", "tavily", "brave"]
# The regions that offer AgentCore Web Search (2026-11).
WebSearchRegion = Literal[
    "us-east-1",
    "us-east-2",
    "us-west-2",
    "ap-southeast-2",
    "ap-northeast-1",
    "eu-west-1",
]


class _Section(BaseModel):
    # Reject unknown keys so a YAML typo (e.g. ``max_total_token``) fails loudly
    # instead of silently falling back to the default.
    model_config = ConfigDict(extra="forbid")
    # Keys a section no longer has but an older config.yaml may still set:
    # each is dropped with a warning naming why, instead of failing the load.
    retired_keys: ClassVar[dict[str, str]] = {}

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        if not (isinstance(data, dict) and cls.retired_keys):
            return data
        kept = dict(data)
        for key, reason in cls.retired_keys.items():
            if key in kept:
                del kept[key]
                logger.warning(
                    "Config key '%s' of %s is ignored and can be deleted: %s",
                    key,
                    cls.__name__,
                    reason,
                )
        return kept


class Github(_Section):
    enabled: bool = Field(default=False)
    repo_name: str | None = Field(default=None)
    base_branch: str = Field(default="main")
    branch_prefix: str = Field(default="paper-reviews")
    author_name: str = Field(default="Scholar Lens Bot")
    author_email: EmailStr | None = Field(default=None)
    # Primary (lead) category label written to each artifact's front matter, by
    # artifact type. These are the values a blog's category tabs filter on, so
    # they are configurable to match the target blog without code changes.
    # Defaults are generic; override per-blog (e.g. to align with a Jekyll site's
    # category pages).
    review_category: str = Field(default="Paper Reviews")
    summary_category: str = Field(default="Paper Summaries")
    tech_guide_category: str = Field(default="Tech Guides")
    survey_category: str = Field(default="Paper Surveys")
    retired_keys: ClassVar[dict[str, str]] = {
        "public_assets": (
            "uploads to S3 are always private; posts load their images from "
            "the blog repository."
        ),
    }

    @model_validator(mode="after")
    def _check_repo(self) -> "Github":
        # Fail at load, not after a run's paid stages reach the PR step.
        owner, _, name = (self.repo_name or "").partition("/")
        if self.enabled and not (owner and name and "/" not in name):
            raise ValueError("github.enabled needs repo_name as 'owner/name'.")
        if self.enabled and not self.author_email:
            # Without it a rerun cannot find the post its branch published and
            # publishes a second copy under a new title.
            raise ValueError(
                "github.enabled needs author_email (the commit identity of "
                "generated posts)."
            )
        if not self.branch_prefix.strip("/"):
            raise ValueError("github.branch_prefix must not be empty.")
        return self


class Resources(_Section):
    # Part of every Batch job name (letters, digits, - and _) and of the
    # stack's resource names, the tightest of which is an IAM role name
    # ("<project>-prod-paper-review-instance", 64 characters).
    project_name: str = Field(min_length=1, max_length=37, pattern=r"^[A-Za-z0-9_-]+$")
    stage: Literal["dev", "prod"] = Field(default="dev")
    profile_name: str | None = Field(default=None)
    default_region_name: str = Field(default="ap-northeast-2")
    bedrock_region_name: str = Field(default="us-west-2")
    s3_bucket_name: str | None = Field(default=None)
    # Keys are built as "<prefix>/…"; the job role's IAM scope is the same.
    s3_prefix: str = Field(
        default="scholar-lens", pattern=r"^[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*$"
    )
    vpc_id: str | None = Field(default=None)
    subnet_ids: list[str] | None = Field(default=None)
    email_address: EmailStr | None = Field(default=None)
    # Monthly cost budget (USD) and a cost anomaly monitor over everything
    # tagged with the project, local runs' Bedrock calls included; alerts go
    # to email_address. None: neither.
    monthly_budget_usd: float | None = Field(default=None, gt=0)
    github: Github = Field(default_factory=Github)

    @model_validator(mode="after")
    def _check_network(self) -> "Resources":
        # The stack uses an existing VPC only with its subnets; either alone
        # would build a new VPC with a NAT gateway instead.
        if bool(self.vpc_id) != bool(self.subnet_ids):
            raise ValueError("resources.vpc_id and subnet_ids go together.")
        if self.monthly_budget_usd and not self.email_address:
            # The budget alerts by e-mail; without an address there would be
            # no budget at all, silently.
            raise ValueError("resources.monthly_budget_usd needs email_address.")
        return self


class Paper(_Section):
    figure_analysis_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )
    citation_extraction_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_SONNET
    )
    attributes_extraction_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )


class Code(_Section):
    code_analysis_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )
    code_summarization_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )
    embed_model_id: EmbeddingModelId = Field(default=EmbeddingModelId.TITAN_EMBED_V2)
    chunk_size: int = Field(default=1024, gt=0, le=1_000_000)
    chunk_overlap: int = Field(default=256, ge=0)
    # Bound indexing cost: the most relevant files and chunks of the repos.
    max_files: int = Field(default=150, gt=0)
    max_chunks: int = Field(default=400, gt=0)

    @model_validator(mode="after")
    def _check_overlap_lt_size(self) -> "Code":
        # overlap >= size makes RecursiveCharacterTextSplitter loop/misbehave.
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )
        return self


class Citations(_Section):
    citation_summarization_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )
    # When True, download each cited paper's full text (slow, arXiv-heavy). When
    # False (default), summarise from the abstract resolved via Crossref, then
    # OpenAlex, then Semantic Scholar (only with an API key), then arXiv — far
    # fewer calls and no arXiv rate-limit storms.
    prefer_full_text: bool = Field(default=False)


# The keys of the removed evidence-ledger paper engine (docs/adr/0005), the
# same under ``explanation`` and ``summary``.
_RETIRED_PAPER_ENGINE_KEYS = (
    "engine",
    "reader_model_id",
    "min_total_chars",
    "max_total_chars",
    "chars_per_reader",
)


def _refuse_removed_engine(data: Any, section: str) -> Any:
    """A config that asks for the removed evidence engine fails to load
    (as a request asking for it is refused) instead of running another
    engine; ``engine: sections`` and the other retired keys are dropped
    with a warning."""
    if isinstance(data, dict) and data.get("engine") == "evidence":
        raise ValueError(
            f"{section}.engine: evidence is no longer supported (docs/adr/0005); "
            "drop the key, the sections engine writes every review and summary."
        )
    return data


_RETIRED_PAPER_ENGINE = (
    "the evidence-ledger paper engine was removed; the sections engine "
    "writes every review and summary (docs/adr/0005)."
)


class Explanation(_Section):
    @model_validator(mode="before")
    @classmethod
    def _no_removed_engine(cls, data: Any) -> Any:
        return _refuse_removed_engine(data, "explanation")

    # Plans the review from the whole paper and edits the assembled article.
    paper_planning_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    # Writes each planned section.
    paper_synthesis_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    # Checks each section against its brief (0-100 + missing items) and gates
    # the revise loop. An Opus-tier judge keeps scores stable.
    paper_evaluation_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    # Sections engine: writes the subtitle, TL;DR and closing assessment from
    # the edited review.
    paper_finalization_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    # The settings of the evidence-ledger paper engine, removed (ADR 0005):
    # the sections engine writes every review.
    retired_keys: ClassVar[dict[str, str]] = {
        key: _RETIRED_PAPER_ENGINE for key in _RETIRED_PAPER_ENGINE_KEYS
    }

    # Sections engine: thinking for the section judge and writer.
    evaluator_enable_thinking: bool = Field(default=False)
    synthesizer_enable_thinking: bool = Field(default=False)
    thinking_effort: ThinkingEffort = Field(default="medium")
    # Planning and whole-article editing decide coverage and consistency, so
    # they think harder than the per-section calls.
    planning_effort: ThinkingEffort = Field(default="high")
    # Sections engine: a section scoring below min_quality_score, or missing a
    # must-cover item, is revised; max_synthesis_attempts counts drafts per
    # section.
    min_quality_score: int = Field(default=70, ge=0, le=100)
    max_synthesis_attempts: int = Field(default=3, ge=1, le=6)
    # Upper bound on planned sections; overflow is merged into the last one.
    max_sections: int = Field(default=20, ge=1, le=60)
    # Sections engine: whole-article edit passes; a second pass runs only for
    # reported coverage gaps or skipped edits. 0 disables editing.
    max_edit_rounds: int = Field(default=2, ge=0, le=3)
    # Sections engine: after the edit pass, check the whole body against the
    # paper (numbers with their sources) and fix what it finds in one editor
    # round; what is left becomes PR notes.
    check_body_claims: bool = Field(default=True)
    # Sections engine: hard total-token ceiling for one review run (None = no
    # limit; max_cost_usd applies too). The default
    # leaves ~6x headroom over a LoRA-length paper (~1.4M tokens, ~$6 on Opus
    # 5.5) and stops a runaway run near $40.
    max_total_tokens: int | None = Field(default=8_000_000, gt=0)
    # Sections engine: hard ceiling on one run's estimated cost (list prices,
    # USD; None = no limit). Typical costs: docs/getting-started.md, section 9.
    max_cost_usd: float | None = Field(default=40.0, gt=0)


class Summary(_Section):
    @model_validator(mode="before")
    @classmethod
    def _no_removed_engine(cls, data: Any) -> Any:
        return _refuse_removed_engine(data, "summary")

    summary_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_OPUS)
    # The settings of the evidence-ledger paper engine, removed (ADR 0005):
    # the sections engine writes every summary.
    retired_keys: ClassVar[dict[str, str]] = {
        key: _RETIRED_PAPER_ENGINE for key in _RETIRED_PAPER_ENGINE_KEYS
    }

    # Sections engine.
    summarizer_enable_thinking: bool = Field(default=False)
    # Sections engine: check the finished summary against the paper (numbers
    # with their sources) and fix what it finds once; the rest become notes.
    check_claims: bool = Field(default=True)
    thinking_effort: ThinkingEffort = Field(default="medium")
    # Sections engine: hard total-token ceiling for one summary run (None = no
    # limit; max_cost_usd applies too); a typical summary uses ~0.13M tokens.
    max_total_tokens: int | None = Field(default=1_000_000, gt=0)
    # Sections engine: hard ceiling on one run's estimated cost (list prices,
    # USD; None = no limit). Typical costs: docs/getting-started.md, section 9.
    max_cost_usd: float | None = Field(default=12.0, gt=0)


# The default demoted domain classes of ``tech_guide.demoted_domains``.
DEMOTED_DOMAINS: dict[str, tuple[str, ...]] = {
    "forum": (
        "stackoverflow.com",
        "*.stackexchange.com",
        "reddit.com",
        "news.ycombinator.com",
        "discuss.*",
        "forum.*",
        "forums.*",
        "community.*",
    ),
    "social": ("x.com", "twitter.com", "linkedin.com", "facebook.com", "youtube.com"),
    "aggregator": ("*.libhunt.com", "stackshare.io", "alternativeto.net"),
}


class TechGuide(_Section):
    # The guide is written by the evidence engine (docs/design.md 4.2, 4.5): the
    # relevance model gates the sources, plans the searches and files the
    # guide; reading agents use the synopsis model, the outline and sections
    # the writing model and the checks the evaluation model.
    relevance_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_HAIKU
    )
    synopsis_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_SONNET
    )
    writing_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_OPUS)
    evaluation_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    thinking_effort: ThinkingEffort = Field(default="medium")
    # Deep-research planning: derive web-search queries from the seed docs so the
    # guide draws on complementary material, not just a single page. Requires a
    # search backend below; a no-op otherwise.
    auto_research: bool = Field(default=True)
    # The search backends in order: a query a backend fails goes to the next.
    # agentcore (AgentCore Web Search) signs with the run's AWS credentials;
    # tavily and brave are left out while their API key is unset.
    web_search: list[SearchBackend] = Field(
        default_factory=lambda: list(get_args(SearchBackend))
    )
    # A region that offers AgentCore Web Search (not every region does; the
    # stack grants the call in this one).
    web_search_region: WebSearchRegion = Field(default="ap-northeast-1")
    max_research_queries: int = Field(default=6, gt=0)
    # How many top search-result pages to fetch into the corpus so the gathered
    # material reaches the section writer (not just the outline planner); taken
    # round-robin across the queries, so 12 reads the top two of each.
    fetch_top_results: int = Field(default=12, ge=0)
    # Search results are ranked by source authority, then publication year,
    # then search rank; at most this many of the fetched pages are
    # third-party (or a demoted class below), the rest go to the official
    # docs and repository.
    max_third_party_pages: int = Field(default=4, ge=0)
    # Of the fetched result pages, this many slots are kept for primary
    # non-official material (papers, the project's design docs and posts,
    # reference-quality pages) while such results remain, so official pages
    # cannot fill every slot and the guide keeps its design rationale. The
    # third-party cap above still bounds them; demoted classes never count.
    # 3 is a quarter of the default fetch budget, within the default cap.
    min_secondary_pages: int = Field(default=3, ge=0)
    # A requested docs page without a version in its path makes official the
    # deepest prefix of its path that at least this share of its own
    # same-host links (navigation and content) stay under: a docs site's
    # sidebar keeps most links inside the product, while the header's few
    # links to other products, a blog or a forum fall outside. 0.6 is a
    # clear majority that a handful of header and footer links cannot reach.
    official_scope_link_share: float = Field(default=0.6, gt=0, le=1)
    # Domain classes (e.g. forum, social, aggregator) -> host patterns
    # ("example.com" with its subdomains, "*.example.com", "forum.*"): their
    # pages rank last and count as third-party (config-template.yaml lists
    # the same defaults; a test keeps the two equal).
    demoted_domains: dict[str, list[str]] = Field(
        default_factory=lambda: {k: list(v) for k, v in DEMOTED_DOMAINS.items()}
    )
    # Domains the search backends leave out (AgentCore and Tavily filters,
    # Brave -site:); "*.example.com" is sent as example.com.
    excluded_domains: list[str] = Field(default_factory=list)
    # The gathered corpus (queries, results, pages and their records) is
    # saved under a hash of the inputs and reused by a rerun with the same
    # inputs within this many days (0 = always gather again; the CLI's
    # --fresh-sources forces a fresh gather once).
    source_snapshot_ttl_days: float = Field(default=7.0, ge=0)
    # Upper bound on guide sections, told to the outline planner so it plans a
    # self-contained guide (usage, internals and integration) within it.
    # Fewer, deeper sections: each teaches its features once (the guide's
    # facts and code are checked; more sections, more places to slip).
    max_sections: int = Field(default=11, ge=3, le=30)
    # Hard ceiling on one run's estimated cost (list prices, USD; None = no
    # limit). Typical costs: docs/getting-started.md, section 9.
    max_cost_usd: float | None = Field(default=60.0, gt=0)
    # Pages read (the docs and reference material first) and the guide's
    # prose characters (Korean).
    max_sources_read: int = Field(default=40, ge=1, le=120)
    min_total_chars: int = Field(default=25_000, ge=5_000, le=200_000)
    max_total_chars: int = Field(default=45_000, ge=5_000, le=200_000)
    # Run the guide's Python examples in order in an AgentCore Code
    # Interpreter sandbox (no credentials) and fix a block that fails as
    # pasted. A Batch job uses the stack's interpreter (public network, so
    # the docs' packages install); a local run uses ``code_interpreter_id``,
    # by default AWS's system interpreter (no network, nothing installed).
    run_examples: bool = False
    code_interpreter_id: str | None = None
    # The time one block and the whole program may run (seconds).
    run_block_timeout_s: int = Field(default=60, ge=5, le=600)
    # At most 840: one synchronous Code Interpreter call may take 15 minutes.
    run_timeout_s: int = Field(default=600, ge=30, le=840)

    @field_validator("excluded_domains")
    @classmethod
    def _plain_domains(cls, domains: list[str]) -> list[str]:
        # A URL or a path is sent to the search backends as is, and AgentCore
        # rejects every query that carries one (at most 100 domains).
        bad = [d for d in domains if not _EXCLUDED_DOMAIN.fullmatch(d.strip())]
        if bad:
            raise ValueError(f"excluded_domains must be host names: {bad}")
        if len(domains) > 100:
            raise ValueError("excluded_domains holds at most 100 domains")
        return domains

    @model_validator(mode="after")
    def _length_range(self) -> "TechGuide":
        if self.min_total_chars > self.max_total_chars:
            raise ValueError("tech_guide.min_total_chars exceeds max_total_chars")
        return self


class Survey(_Section):
    # Plan stage: the scope call (lineages, search queries, landmark titles)
    # and the selection call (which papers, lineages and roles).
    scope_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_SONNET)
    selection_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    thinking_effort: ThinkingEffort = Field(default="medium")
    # Papers a survey covers; the selection call picks the count in between
    # from the topic's breadth and the pool.
    min_papers: int = Field(default=6, ge=2, le=50)
    max_papers: int = Field(default=25, ge=2, le=60)
    # Best-ranked candidates the selection call sees.
    candidate_pool: int = Field(default=60, ge=10, le=200)
    # Soft limit on one plan run (None = no limit): past it the repair round
    # is skipped; past 1.5x the run aborts. A plan uses ~50k tokens.
    max_total_tokens: int | None = Field(default=300_000, gt=0)

    # Write stage (`survey write`, the evidence engine; docs/design.md 4.3, 4.5):
    # reading agents use card_model_id, the outline (and the finalization
    # call) outline_model_id, the sections writing_model_id and the checks
    # evaluation_model_id.
    card_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_SONNET)
    outline_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_OPUS)
    writing_model_id: LanguageModelId = Field(default=LanguageModelId.CLAUDE_V5_5_OPUS)
    evaluation_model_id: LanguageModelId = Field(
        default=LanguageModelId.CLAUDE_V5_5_OPUS
    )
    # Post length in characters of prose (Korean; other languages x2.5):
    # each core and supporting paper adds its share to its lineage section,
    # the other sections their depth's size; the total is then scaled into
    # [min_total_chars, max_total_chars].
    chars_per_core_paper: int = Field(default=3_000, ge=500, le=20_000)
    chars_per_supporting_paper: int = Field(default=800, ge=100, le=5_000)
    min_total_chars: int = Field(default=20_000, ge=5_000, le=200_000)
    max_total_chars: int = Field(default=70_000, ge=5_000, le=200_000)
    # Hard ceiling on one write run's estimated cost (list prices, USD; None
    # = no limit). Typical costs: docs/getting-started.md, section 9.
    write_max_cost_usd: float | None = Field(default=60.0, gt=0)

    @model_validator(mode="after")
    def _check_bounds(self) -> "Survey":
        if self.min_total_chars > self.max_total_chars:
            raise ValueError(
                f"min_total_chars ({self.min_total_chars}) must not exceed "
                f"max_total_chars ({self.max_total_chars})."
            )
        if self.min_papers > self.max_papers:
            raise ValueError(
                f"min_papers ({self.min_papers}) must not exceed max_papers "
                f"({self.max_papers})."
            )
        if self.max_papers > self.candidate_pool:
            raise ValueError(
                f"max_papers ({self.max_papers}) must not exceed candidate_pool "
                f"({self.candidate_pool})."
            )
        return self


class ConfigFileError(ValueError):
    """A configuration file with invalid settings."""


class Config(_Section):
    resources: Resources = Field(
        default_factory=lambda: Resources(project_name="scholar-lens")
    )
    paper: Paper = Field(default_factory=Paper)
    code: Code = Field(default_factory=Code)
    citations: Citations = Field(default_factory=Citations)
    explanation: Explanation = Field(default_factory=Explanation)
    summary: Summary = Field(default_factory=Summary)
    tech_guide: TechGuide = Field(default_factory=TechGuide)
    survey: Survey = Field(default_factory=Survey)
    output_language: str = Field(default="Korean", min_length=1)
    # Whose models the run uses: "claude" (Anthropic on Bedrock, as each
    # *_model_id says) or "gpt" (OpenAI on Bedrock: every Claude 5.5 Opus,
    # Sonnet or Haiku id, named or default, becomes its GPT counterpart,
    # model_registry's FAMILY_EQUIVALENTS). Another id (an older Claude, a
    # specific GPT) is kept, so a key can still pin its own model.
    model_family: Literal["claude", "gpt"] = Field(default="claude")

    @model_validator(mode="after")
    def _family_models(self) -> "Config":
        swap = FAMILY_EQUIVALENTS[self.model_family]
        if not swap:
            return self
        for name in type(self).model_fields:
            section = getattr(self, name)
            if not isinstance(section, BaseModel):
                continue
            update = {
                field: swap[value]
                for field, info in type(section).model_fields.items()
                if info.annotation is LanguageModelId
                and (value := getattr(section, field)) in swap
            }
            if update:
                # A copy: a section passed in by the caller stays as it was.
                object.__setattr__(self, name, section.model_copy(update=update))
        return self

    @field_validator("output_language")
    @classmethod
    def _language_name(cls, value: str) -> str:
        # One spelling for every comparison and lookup ("korean" -> "Korean"):
        # fixed titles, alt texts and length targets are keyed by it. A word
        # with other than letters and no known language code is kept as
        # written.
        words = value.split()
        if not words:
            raise ValueError("output_language must name a language")
        # A known ISO 639-1 code names its language, with a region too
        # ("ko", "EN", "ko-KR", "en_US"); a Chinese tag stays as written,
        # its region or script choosing the script ("zh-TW", "zh-Hans").
        names = {code: name for name, code in LANGUAGE_CODES.items()}
        code = primary_subtag(words[0])
        if (
            len(words) == 1
            and code in names
            and (code != "zh" or code == words[0].lower())
        ):
            return names[code]
        return " ".join(w.capitalize() if w.isalpha() else w for w in words)

    @classmethod
    def from_yaml(cls, file_path: str | Path) -> "Config":
        """The configuration in ``file_path``.

        Raises:
            ConfigFileError: The file's settings are invalid (each failing
                key named, with the file).
        """
        with open(file_path, encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        try:
            return cls(**config_data if config_data else {})
        except ValidationError as e:
            raise ConfigFileError(f"{file_path}: {validation_summary(e)}") from e

    @classmethod
    def load(cls) -> "Config":
        """``config.yaml`` next to this module, or the file named by
        ``SCHOLAR_LENS_CONFIG`` (an evaluation run with other settings)."""
        load_dotenv()
        if override := os.environ.get(CONFIG_PATH_ENV):
            return cls.from_yaml(override)
        if CONFIG_PATH.exists():
            return cls.from_yaml(CONFIG_PATH)
        if is_running_in_aws():
            # Defaults have no bucket and GitHub disabled: a job would "succeed"
            # while publishing nothing. Fail instead.
            raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")
        return cls()
