"""Running against another blog: reading its spec, its site language and its
page-title suffix (no network)."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from scholar_lens import bootstrap
from scholar_lens.adapters.conventions_file import load_local_conventions
from scholar_lens.adapters.github import conventions as blog_conventions
from scholar_lens.adapters.github.conventions import (
    BlogConventionsUnavailableError,
    load_conventions,
)
from scholar_lens.application.use_cases import paper as paper_pipeline
from scholar_lens.configs import Config
from scholar_lens.domain.conventions import TypeSpec, primary_subtag
from scholar_lens.domain.validation import validate_post
from scholar_lens.sections_engine import writers as sections_writers


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status}", response=response)


class TestReadingTheSpec:
    @pytest.fixture
    def calls(self, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        """Each fetch takes the next outcome (an exception is raised)."""
        outcomes: list[Any] = []
        made: list[Any] = []

        def fetch(repo_name: str, branch: str, token: str | None) -> str | None:
            made.append(outcome := outcomes.pop(0))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome  # type: ignore[no-any-return]

        monkeypatch.setattr(blog_conventions, "fetch_blog_conventions", fetch)
        monkeypatch.setattr(blog_conventions, "_sleep", lambda seconds: None)
        self.outcomes = outcomes
        return made

    def _load(self) -> Any:
        return load_conventions(
            repo_name="o/r", branch="main", token="t", use_blog=True
        )

    @pytest.mark.parametrize(
        "blip",
        [requests.ConnectionError("reset"), requests.Timeout("slow"), _http_error(429)],
        ids=["connection", "timeout", "429"],
    )
    def test_a_blip_is_read_again(self, calls: list[Any], blip: Exception) -> None:
        self.outcomes += [blip, _http_error(502), _reference_text()]
        assert self._load() == load_local_conventions()
        assert len(calls) == 3

    def test_a_lasting_outage_stops_the_run_after_three_tries(
        self, calls: list[Any]
    ) -> None:
        self.outcomes += [requests.ConnectionError("down")] * 3
        with pytest.raises(BlogConventionsUnavailableError, match="retry the run"):
            self._load()
        assert len(calls) == 3

    @pytest.mark.parametrize("status", [401, 403])
    def test_a_refusal_is_not_retried_and_names_the_token(
        self, calls: list[Any], status: int
    ) -> None:
        self.outcomes += [_http_error(status)]
        with pytest.raises(BlogConventionsUnavailableError) as error:
            self._load()
        assert len(calls) == 1
        assert "check GITHUB_TOKEN" in str(error.value)
        assert "retry" not in str(error.value)


def _reference_text() -> str:
    from scholar_lens.adapters.conventions_file import LOCAL_CONVENTIONS_PATH

    return LOCAL_CONVENTIONS_PATH.read_text(encoding="utf-8")


class TestRegionTags:
    @pytest.mark.parametrize(
        ("tag", "primary"),
        [("en-US", "en"), ("zh_CN", "zh"), ("EN", "en"), ("zh-Hant-TW", "zh")],
    )
    def test_the_primary_subtag(self, tag: str, primary: str) -> None:
        assert primary_subtag(tag) == primary

    @pytest.mark.parametrize(
        ("site", "output", "ok"),
        [
            ("en-US", "English", True),
            ("zh-CN", "Chinese", True),
            ("pt_BR", "Portuguese", True),
            ("en-GB", "Korean", False),
            ("zh-TW", "zh-TW", True),
            ("ko", "zh-TW", False),
        ],
    )
    def test_a_region_tag_is_its_language(
        self, site: str, output: str, ok: bool
    ) -> None:
        spec = load_local_conventions().model_copy(update={"languages": [site]})
        assert (spec.language_problem(output) == "") is ok

    def test_a_regional_korean_site_still_checks_alt_text(self) -> None:
        spec = load_local_conventions().model_copy(update={"languages": ["ko-KR"]})
        post = (
            '---\nlayout: post\ntitle: "T"\n---\n## TL;DR\n\n한국어 본문입니다.\n\n'
            "![Low-rank update](/assets/images/x-1.png)\n"
        )
        assert any(v.rule == "image-alt" for v in validate_post(post, spec, "review"))

    def test_translation_files_use_the_spec_tag_as_written(self) -> None:
        spec = load_local_conventions().model_copy(
            update={"languages": ["ko", "en-US"]}
        )
        assert spec.translation_slug("x", "en-US") == "x-en-US"
        assert spec.translation_suffixes == ("-en-US",)


@pytest.mark.parametrize(
    ("given", "name"),
    [
        ("ko", "Korean"),
        ("EN", "English"),
        ("ja", "Japanese"),
        ("ko-KR", "Korean"),
        ("en_US", "English"),
        ("zh-TW", "zh-TW"),
        ("zh", "Chinese"),
        ("Klingon", "Klingon"),
    ],
)
def test_output_language_may_be_a_code(given: str, name: str) -> None:
    assert Config(output_language=given).output_language == name


class TestTitleSuffixWiring:
    """The blog's <title> suffix reaches both paper engines."""

    @staticmethod
    def _spec() -> Any:
        spec = load_local_conventions()
        types = dict(spec.types)
        types["Paper Reviews"] = TypeSpec(paper=True, title_suffix={"ko": "Review"})
        types["Paper Summaries"] = TypeSpec(paper=True, title_suffix={"ko": "Brief"})
        return spec.model_copy(update={"types": types})

    def test_the_sections_engine_gets_the_suffixes(self) -> None:
        context = MagicMock()
        context.config = Config()
        context.require_conventions.return_value = self._spec()
        writer = bootstrap.PaperToolkit(context).sections()
        assert writer.review_title_suffix == " Review"
        assert writer.summary_title_suffix == " Brief"

    @pytest.mark.parametrize(
        ("method", "cls", "suffix"),
        [("review", "PaperReviewer", " R"), ("summary", "PaperSummarizer", " S")],
    )
    def test_the_sections_writers_pass_them_on(
        self, monkeypatch: pytest.MonkeyPatch, method: str, cls: str, suffix: str
    ) -> None:
        seen: dict[str, Any] = {}

        class Stop(Exception):
            pass

        def capture(*args: Any, **kwargs: Any) -> Any:
            seen.update(kwargs)
            raise Stop

        monkeypatch.setattr(sections_writers, cls, capture)
        writer = sections_writers.SectionsPaperWriter(
            explanation=Config().explanation,
            summary=Config().summary,
            language="Korean",
            boto_session=MagicMock(),
            review_title_suffix=" R",
            summary_title_suffix=" S",
        )
        extra = (
            {"citation_summarizer": MagicMock(), "code_retriever": None}
            if method == "review"
            else {}
        )
        with pytest.raises(Stop):
            asyncio.run(
                getattr(writer, method)(
                    MagicMock(),
                    translation_guideline=None,
                    tracker=MagicMock(),
                    **extra,
                )
            )
        assert seen["title_suffix"] == suffix

    @pytest.mark.parametrize(
        ("post", "suffix"), [("review", " Review"), ("summary", " Brief")]
    )
    def test_the_evidence_engine_gets_the_suffix(
        self, monkeypatch: pytest.MonkeyPatch, post: str, suffix: str
    ) -> None:
        seen: list[Any] = []

        class Stop(Exception):
            pass

        def capture(model: Any, settings: Any, **kwargs: Any) -> Any:
            seen.append(settings)
            raise Stop

        monkeypatch.setattr(paper_pipeline, "EvidencePaperEngine", capture)
        monkeypatch.setattr(paper_pipeline, "paper_documents", lambda paper: ([], []))
        context = MagicMock()
        context.config = Config()
        context.require_conventions.return_value = self._spec()
        with pytest.raises(Stop):
            asyncio.run(
                paper_pipeline.write_paper_with_evidence(
                    context,
                    MagicMock(),
                    MagicMock(),
                    post=post,  # type: ignore[arg-type]
                    translation_guideline=None,
                    tracker=MagicMock(),
                )
            )
        assert seen[0].title_suffix == suffix


class TestTheRealFetch:
    """fetch_blog_conventions and its retries against a stubbed GitHub."""

    @pytest.fixture
    def responses(self, monkeypatch: pytest.MonkeyPatch) -> list[requests.Response]:
        queue: list[requests.Response] = []
        self.requested: list[str] = []

        def get(url: str, **kwargs: Any) -> requests.Response:
            self.requested.append(url)
            return queue.pop(0)

        monkeypatch.setattr(blog_conventions.requests, "get", get)
        monkeypatch.setattr(blog_conventions, "_sleep", lambda seconds: None)
        return queue

    @staticmethod
    def _response(
        status: int, text: str = "", headers: dict[str, str] | None = None
    ) -> requests.Response:
        response = requests.Response()
        response.status_code = status
        response._content = text.encode()
        response.headers.update(headers or {})
        return response

    def _load(self, token: str | None = "t") -> Any:
        return load_conventions(
            repo_name="o/r", branch="main", token=token, use_blog=True
        )

    def test_a_404_is_no_spec(self, responses: list[requests.Response]) -> None:
        responses.append(self._response(404))
        assert blog_conventions.fetch_blog_conventions("o/r", "main", None) is None
        assert self.requested[0].endswith(
            "/repos/o/r/contents/_data/post_conventions.yml"
        )

    def test_a_500_is_asked_again_then_raises(
        self, responses: list[requests.Response]
    ) -> None:
        responses += [self._response(500)] * 3
        with pytest.raises(BlogConventionsUnavailableError, match="failed 3 times"):
            self._load()
        assert len(self.requested) == 3

    def test_a_500_then_the_spec(self, responses: list[requests.Response]) -> None:
        responses += [self._response(500), self._response(200, _reference_text())]
        assert self._load() == load_local_conventions()
        assert len(self.requested) == 2

    def test_a_401_is_not_asked_again(self, responses: list[requests.Response]) -> None:
        responses.append(self._response(401))
        with pytest.raises(BlogConventionsUnavailableError, match="check GITHUB_TOKEN"):
            self._load()
        assert len(self.requested) == 1

    def test_a_403_without_a_token_says_so(
        self, responses: list[requests.Response]
    ) -> None:
        responses.append(self._response(403))
        with pytest.raises(BlogConventionsUnavailableError, match="is not set"):
            self._load(token=None)

    def test_a_403_at_the_rate_limit_says_so(
        self, responses: list[requests.Response]
    ) -> None:
        responses.append(self._response(403, headers={"X-RateLimit-Remaining": "0"}))
        with pytest.raises(BlogConventionsUnavailableError) as error:
            self._load(token=None)
        assert "rate limit is used up" in str(error.value)
        assert "set GITHUB_TOKEN" in str(error.value)
        assert len(self.requested) == 1
