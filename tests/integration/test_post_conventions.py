"""Loading the blog's conventions and existing tags (no network)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
import requests
import yaml

from scholar_lens.adapters.conventions_file import (
    LOCAL_CONVENTIONS_PATH,
    load_local_conventions,
)
from scholar_lens.adapters.github import conventions as post_conventions
from scholar_lens.adapters.github.conventions import (
    BlogConventionsUnavailableError,
    MissingBlogConventionsError,
    load_conventions,
)
from scholar_lens.domain import conventions as domain_conventions


class _Response:
    def __init__(self, payload: Any = None, text: str = "", status: int = 200) -> None:
        self._payload, self.text, self.status_code = payload, text, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)  # type: ignore[arg-type]

    def json(self) -> Any:
        return self._payload


class TestFetchBlogPosts:
    def test_reads_front_matter_and_retries_a_transient_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        posts = {
            "a": (
                '---\ntitle: "A"\ntags: ["GraphRAG", "Knowledge-Graph"]\n'
                "description: >-\n  Graph RAG는 전역 질문에 답합니다.\n"
                "lang: ko\ntranslation_id: a\n---\nbody"
            ),
            "b": '---\ntitle: "B"\ntags: ["GraphRAG"]\n---\nbody',
            "flaky": '---\ntitle: "C"\n---\nbody',
        }
        tree = [
            {"type": "blob", "path": "_posts/2025-01-01-a.md", "sha": "a"},
            {"type": "blob", "path": "_posts/2024/2024-01-01-b.md", "sha": "b"},
            {"type": "blob", "path": "_posts/2024-01-02-flaky.md", "sha": "flaky"},
            {"type": "blob", "path": "README.md", "sha": "r"},
            {"type": "tree", "path": "_posts/2024", "sha": "t"},
        ]
        requested: list[str] = []

        def fake_get(url: str, **kwargs: Any) -> _Response:
            requested.append(url)
            if "/git/trees/" in url:
                assert kwargs["params"] == {"recursive": "1"}
                return _Response({"tree": tree, "truncated": False})
            sha = url.rsplit("/", 1)[1]
            if sha == "flaky" and requested.count(url) == 1:
                return _Response(status=502)  # once
            return _Response(text=posts[sha])

        monkeypatch.setattr(post_conventions.requests, "get", fake_get)
        monkeypatch.setattr(post_conventions, "_sleep", lambda seconds: None)
        posts_read = post_conventions.fetch_blog_posts("o/r", "main", None)
        assert [p.path for p in posts_read] == [
            "_posts/2025-01-01-a.md",
            "_posts/2024/2024-01-01-b.md",
            "_posts/2024-01-02-flaky.md",
        ]
        first = posts_read[0]
        assert first.description == "Graph RAG는 전역 질문에 답합니다."
        assert (first.lang, first.translation_id) == ("ko", "a")
        assert posts_read[1].description is None
        assert list(domain_conventions.tag_counts(posts_read).items()) == [
            ("GraphRAG", 2),
            ("Knowledge-Graph", 1),
        ]
        assert not any(url.endswith("/r") for url in requested)


def test_a_post_that_stays_unreadable_fails_the_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A partial list could miss the post a rerun replaces (a second copy).
    tree = [{"type": "blob", "path": "_posts/2025-01-01-a.md", "sha": "a"}]

    def fake_get(url: str, **kwargs: Any) -> _Response:
        if "/git/trees/" in url:
            return _Response({"tree": tree})
        return _Response(status=500)

    monkeypatch.setattr(post_conventions.requests, "get", fake_get)
    monkeypatch.setattr(post_conventions, "_sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="could not read 1 of 1"):
        post_conventions.fetch_blog_posts("o/r", "main", None)


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2026-01-05 03:00:00", datetime(2026, 1, 5, 3, tzinfo=UTC)),  # UTC
        ("2026-01-05 12:00:00 +0900", datetime(2026, 1, 5, 3, tzinfo=UTC)),
        ('"2026-01-05T12:00:00+09:00"', datetime(2026, 1, 5, 3, tzinfo=UTC)),
        ("2026-01-05", datetime(2026, 1, 5, tzinfo=UTC)),
        ("someday", None),
    ],
)
def test_a_post_date_and_categories_are_read(
    date: str, expected: datetime | None
) -> None:
    # What a regenerated post keeps: the instant Jekyll dates the post at
    # (the blog builds in UTC) and its categories.
    text = f'---\ndate: {date}\ncategories: ["Tech Guides", "Language-Models"]\n---\n'
    post = domain_conventions.parse_blog_post("_posts/2026-01-05-x.md", text)
    assert post.date == expected
    assert post.categories == ["Tech Guides", "Language-Models"]
    assert post.topic == "Language-Models"


class TestLoadConventions:
    @pytest.fixture
    def local(self) -> Any:
        return load_local_conventions()

    def _fetch(self, monkeypatch: pytest.MonkeyPatch, outcome: Any) -> None:
        def fetch(repo_name: str, branch: str, token: str | None) -> str | None:
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        monkeypatch.setattr(post_conventions, "fetch_blog_conventions", fetch)
        monkeypatch.setattr(post_conventions, "_sleep", lambda seconds: None)

    def test_blog_unused_returns_the_reference_spec(self, local: Any) -> None:
        assert (
            load_conventions(repo_name="o/r", branch="main", token=None, use_blog=False)
            == local
        )

    def test_an_unreachable_blog_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # With GitHub enabled the reference spec is never a stand-in: the PR
        # would fail too, and the re-read before publishing must not mistake
        # it for a blog change.
        self._fetch(monkeypatch, requests.ConnectionError("down"))
        with pytest.raises(BlogConventionsUnavailableError) as error:
            load_conventions(repo_name="o/r", branch="main", token=None, use_blog=True)
        assert "o/r@main" in str(error.value) and "enabled: false" in str(error.value)
        assert isinstance(error.value.__cause__, requests.ConnectionError)

    def test_a_blog_without_the_file_is_a_setup_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The reference spec describes another blog: a run must not write to
        # it silently, and the message says how to set the blog up.
        self._fetch(monkeypatch, None)
        with pytest.raises(MissingBlogConventionsError) as error:
            load_conventions(repo_name="o/r", branch="main", token=None, use_blog=True)
        assert "o/r@main has no _data/post_conventions.yml" in str(error.value)
        assert "Copy assets/post_conventions.yml" in str(error.value)

    def test_blog_rules_win_when_they_differ(
        self, monkeypatch: pytest.MonkeyPatch, local: Any
    ) -> None:
        text = LOCAL_CONVENTIONS_PATH.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        retired = data["tags"]["controlled"].pop()
        self._fetch(monkeypatch, yaml.safe_dump(data))
        blog = load_conventions(
            repo_name="o/r", branch="main", token=None, use_blog=True
        )
        assert blog != local and retired not in blog.tags.controlled


def test_fetch_blog_posts_fails_when_most_posts_are_unreadable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tree = [
        {"type": "blob", "path": f"_posts/2025-01-0{i}-p.md", "sha": str(i)}
        for i in range(1, 4)
    ]
    requested: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> _Response:
        requested.append(url)
        if "/git/trees/" in url:
            return _Response({"tree": tree})
        if url.endswith("/1"):
            return _Response(text='---\ntags: ["A"]\n---\n')
        return _Response(status=403)

    monkeypatch.setattr(post_conventions.requests, "get", fake_get)
    with pytest.raises(RuntimeError, match="2 of 3"):
        post_conventions.fetch_blog_posts("o/r", "feat/x", None)
    assert requested[0].endswith("/git/trees/feat%2Fx")


class TestSiteLanguage:
    """Posts are written in the blog's site language (the spec's first)."""

    @pytest.mark.parametrize(
        ("languages", "output", "ok"),
        [
            (["ko", "en"], "Korean", True),
            (["ko", "en"], "English", False),
            (["en"], "English", True),
            (["en", "ko"], "Korean", False),
            (["ja"], "Japanese", True),
            # A name without a known code is not checked.
            (["ko"], "Klingon", True),
        ],
    )
    def test_the_output_language_must_be_the_site_language(
        self, languages: list[str], output: str, ok: bool
    ) -> None:
        spec = load_local_conventions().model_copy(update={"languages": languages})
        assert (spec.language_problem(output) == "") is ok

    def test_a_mismatch_stops_before_any_model_call(self) -> None:
        from scholar_lens.application.run import check_post_type

        spec = load_local_conventions()
        with pytest.raises(ValueError, match="output_language: 'English' \\(en\\)"):
            check_post_type(
                spec,
                "Paper Reviews",
                "review_category",
                artifact="review",
                language="English",
            )
        check_post_type(
            spec,
            "Paper Reviews",
            "review_category",
            artifact="review",
            language="Korean",
        )

    def test_the_spec_must_list_a_language(self) -> None:
        data = yaml.safe_load(LOCAL_CONVENTIONS_PATH.read_text(encoding="utf-8"))
        for languages in ([], None):
            data["languages"] = languages
            if languages is None:
                del data["languages"]
            with pytest.raises(ValueError, match="languages"):
                domain_conventions.PostConventions.model_validate(data)


class TestPaperTitleSuffix:
    """The early description check measures the blog's own <title>."""

    def test_the_page_title_is_the_title_and_the_blogs_suffix(self) -> None:
        from scholar_lens.domain.validation import paper_page_title

        assert paper_page_title("T", " 논문 리뷰") == "T 논문 리뷰"
        assert paper_page_title("T", "") == "T"

    def test_the_run_takes_it_from_the_spec(self) -> None:
        from types import SimpleNamespace

        from scholar_lens.application.use_cases.paper import paper_title_suffix
        from scholar_lens.configs import Config

        config = Config()
        spec = load_local_conventions()
        context = SimpleNamespace(config=config, require_conventions=lambda: spec)
        assert paper_title_suffix(context, "review") == " 논문 리뷰"  # type: ignore[arg-type]
        assert paper_title_suffix(context, "summary") == " 논문 요약"  # type: ignore[arg-type]
        english = spec.model_copy(update={"languages": ["en"]})
        context.require_conventions = lambda: english
        assert paper_title_suffix(context, "review") == ""  # type: ignore[arg-type]
