"""Tests for the pure pieces of the arXiv handler (pydantic model + helpers).

The real arXiv API is never contacted. The only outbound call in scope is the
DOI-validation ``requests.get`` to doi.org inside ``ArxivMetadata`` validation,
which is mocked with ``responses`` (or proven not to fire at all).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from scholar_lens.adapters.scholarly import arxiv as arxiv_handler
from scholar_lens.adapters.scholarly.arxiv import ArxivHandler, ArxivMetadata


class _NoWaitLimiter:
    def acquire(self) -> None:
        pass

    def penalize(self, seconds: float) -> None:
        pass


def _handler_with(client: object, **kwargs: Any) -> ArxivHandler:
    """A handler on a fake client that never waits (the process-wide limiter
    allows one request per 3 s)."""
    return ArxivHandler(client=client, rate_limiter=_NoWaitLimiter(), **kwargs)  # type: ignore[arg-type]


PUBLISHED = datetime(2024, 1, 1, 12, 0, 0)
UPDATED = datetime(2024, 1, 2, 12, 0, 0)


def _base_kwargs(**overrides: object) -> dict[str, object]:
    # The default ``arxiv_id`` is a NON-arXiv slug so the ``mode="before"`` DOI
    # validator never matches the arXiv-id pattern and never makes a network
    # call. Tests that exercise the DOI lookup override ``arxiv_id`` with a real
    # id AND activate ``responses`` to mock doi.org.
    kwargs: dict[str, object] = {
        "arxiv_id": "test-paper-001",
        "title": "A Title",
        "authors": ["Alice"],
        "published": PUBLISHED,
        "updated": UPDATED,
        "doi": None,
    }
    kwargs.update(overrides)
    return kwargs


class TestCleanAbstract:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("  hello   world  ", "hello world"),
            ("line one\n\nline two", "line one line two"),
            ("a\t\tb\n  c", "a b c"),
            ("single", "single"),
        ],
    )
    def test_whitespace_collapsed(self, raw: str, expected: str) -> None:
        meta = ArxivMetadata(**_base_kwargs(abstract=raw))
        assert meta.abstract == expected

    def test_none_abstract_preserved(self) -> None:
        meta = ArxivMetadata(**_base_kwargs(abstract=None))
        assert meta.abstract is None


class TestSetUpdatedIfMissing:
    def test_explicit_updated_is_kept(self) -> None:
        meta = ArxivMetadata(**_base_kwargs())
        assert meta.updated == UPDATED

    def test_missing_updated_falls_back_to_published(self) -> None:
        meta = ArxivMetadata(**_base_kwargs(updated=None))
        assert meta.updated == PUBLISHED

    def test_both_none_raises(self) -> None:
        with pytest.raises(ValueError):
            ArxivMetadata(**_base_kwargs(published=None, updated=None))


class TestGenerateAndValidateDoi:
    # The arXiv DOI is deterministic (10.48550/arXiv.<id>); it is synthesised
    # offline with no doi.org round-trip. None of these touch the network.
    def test_real_id_generates_doi(self) -> None:
        meta = ArxivMetadata(**_base_kwargs(arxiv_id="2401.06066"))
        assert meta.doi == "10.48550/arXiv.2401.06066"

    def test_versioned_id_strips_version_for_doi(self) -> None:
        meta = ArxivMetadata(**_base_kwargs(arxiv_id="2401.06066v3"))
        assert meta.doi == "10.48550/arXiv.2401.06066"

    def test_slug_style_id_generates_no_doi(self) -> None:
        meta = ArxivMetadata(**_base_kwargs(arxiv_id="foo-bar-123"))
        assert meta.doi is None

    def test_explicit_doi_is_preserved(self) -> None:
        meta = ArxivMetadata(
            **_base_kwargs(arxiv_id="foo-bar-123", doi="10.1000/explicit")
        )
        assert meta.doi == "10.1000/explicit"


class _FakePaper:
    def __init__(self, title: str, short_id: str) -> None:
        self.title = title
        self._short_id = short_id

    def get_short_id(self) -> str:
        return self._short_id


class TestSearchByTitleSimilarity:
    def _handler(self, returned: list[_FakePaper]):
        client = MagicMock()
        client.results = MagicMock(return_value=iter(returned))
        return _handler_with(client)

    def test_exact_match_accepted(self) -> None:
        handler = self._handler([_FakePaper("Attention Is All You Need", "1706.03762")])
        assert handler.search_by_title("Attention Is All You Need") == "1706.03762"

    def test_exact_title_beats_a_survey_listed_first(self) -> None:
        title = "Training Compute-Optimal Large Language Models"
        handler = self._handler(
            [
                _FakePaper(f"{title}: A Survey", "2501.00001"),
                _FakePaper(title, "2203.15556"),
            ]
        )
        assert handler.search_by_title(title) == "2203.15556"

    def test_closest_passing_title_without_an_exact_one(self) -> None:
        title = "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
        handler = self._handler(
            [
                _FakePaper(f"{title} Revisited", "2501.00002"),
                # British spelling: not the same string, the closest match.
                _FakePaper(title.replace("Modeling", "Modelling"), "2312.00752"),
            ]
        )
        assert handler.search_by_title(title) == "2312.00752"

    def test_no_match_returns_none(self) -> None:
        handler = self._handler(
            [_FakePaper("Something Entirely Different", "9999.99999")]
        )
        assert handler.search_by_title("Attention Is All You Need") is None

    def test_sibling_version_rejected(self) -> None:
        handler = self._handler([_FakePaper("Qwen2.5 Technical Report", "2412.15115")])
        assert handler.search_by_title("Qwen2 Technical Report") is None

    def test_every_query_failing_raises_instead_of_no_match(self) -> None:
        from scholar_lens.adapters.scholarly.arxiv import ArxivPaperError

        handler = _handler_with(MagicMock())
        handler.client.results = MagicMock(side_effect=RuntimeError("HTTP 503"))
        with pytest.raises(ArxivPaperError, match="title search .* failed: HTTP 503"):
            handler.search_by_title("Few-Shot Learners in Vision")
        assert handler.client.results.call_count == 2  # both queries tried

    def test_one_failed_query_of_two_is_still_no_match(self) -> None:
        handler = _handler_with(MagicMock())
        handler.client.results = MagicMock(
            side_effect=[RuntimeError("HTTP 503"), iter([])]
        )
        assert handler.search_by_title("Few-Shot Learners in Vision") is None

    def test_hyphen_retry_accepts_the_spaced_title(self) -> None:
        handler = _handler_with(MagicMock())
        handler.client.results = MagicMock(
            side_effect=[
                iter([]),
                iter([_FakePaper("Few Shot Learners in Vision", "2001.00001")]),
            ]
        )
        assert handler.search_by_title("Few-Shot Learners in Vision") == "2001.00001"
        queries = [c.args[0].query for c in handler.client.results.call_args_list]
        assert queries == [
            'ti:"Few-Shot Learners in Vision"',
            'ti:"Few Shot Learners in Vision"',
        ]


class TestDownloadFolder:
    def test_unversioned_id_downloads_into_its_own_folder(
        self, monkeypatch, tmp_path
    ) -> None:
        # Regression: "2106.09685" downloaded into "2106_09685v2/" while the
        # rest of the paper lived in "2106_09685/".
        from types import SimpleNamespace

        from scholar_lens.adapters.scholarly.paper_source import ArxivSource

        handler = _handler_with(MagicMock())
        paper = SimpleNamespace(
            get_short_id=lambda: "2106.09685v2", pdf_url="https://arxiv.org/pdf/x"
        )
        handler.client.results = MagicMock(return_value=iter([paper]))
        monkeypatch.setattr(handler, "_download", lambda url, path: path.touch())
        path = ArxivSource("2106.09685", handler=handler).download_pdf(tmp_path)
        assert path == tmp_path / "2106_09685" / "2106_09685.pdf"


class TestFetchMetadataBatch:
    @staticmethod
    def _paper(short_id: str, title: str, authors: list[str]) -> object:
        from types import SimpleNamespace

        return SimpleNamespace(
            get_short_id=lambda: short_id,
            title=title,
            authors=[SimpleNamespace(name=a) for a in authors],
            published=PUBLISHED,
            updated=UPDATED,
            summary="An abstract.",
            journal_ref=None,
            primary_category="cs.CL",
            categories=["cs.CL"],
            doi=None,
            pdf_url=None,
        )

    def test_one_request_per_page_keyed_by_unversioned_id(self) -> None:
        handler = _handler_with(MagicMock(), page_size=2)
        handler.client.results = MagicMock(
            side_effect=[
                iter(
                    [
                        self._paper("1706.03762v7", "Attention", ["A. Vaswani"]),
                        # A record without authors is skipped, not the page.
                        self._paper("2106.09685v2", "LoRA", []),
                    ]
                ),
                iter([self._paper("2305.18290v3", "DPO", ["R. Rafailov"])]),
            ]
        )
        found = handler.fetch_metadata_batch(
            ["1706.03762v5", "2106.09685", "1706.03762", "2305.18290"]
        )
        assert sorted(found) == ["1706.03762", "2305.18290"]
        assert found["1706.03762"].title == "Attention"
        searches = [c.args[0] for c in handler.client.results.call_args_list]
        assert [s.id_list for s in searches] == [
            ["1706.03762", "2106.09685"],
            ["2305.18290"],
        ]

    def test_a_failing_request_raises_after_the_retries(self) -> None:
        waits: list[float] = []
        handler = _handler_with(MagicMock(), max_attempts=2, sleep=waits.append)
        handler.client.results = MagicMock(
            side_effect=ConnectionResetError("connection reset")
        )
        with pytest.raises(arxiv_handler.ArxivPaperError):
            handler.fetch_metadata_batch(["1706.03762"])
        assert handler.client.results.call_count == 2
        assert len(waits) == 1

    @pytest.mark.parametrize(
        ("status", "calls"), [(400, 1), (404, 1), (429, 3), (503, 3)]
    )
    def test_only_a_transient_status_is_retried(self, status: int, calls: int) -> None:
        import arxiv

        handler = _handler_with(MagicMock(), max_attempts=3, sleep=lambda _s: None)
        handler.client.results = MagicMock(
            side_effect=arxiv.HTTPError("https://export.arxiv.org", 0, status)
        )
        with pytest.raises(arxiv_handler.ArxivPaperError):
            handler.fetch_metadata_batch(["1706.03762"])
        assert handler.client.results.call_count == calls

    def test_an_empty_answer_is_asked_again(self) -> None:
        # Regression: arXiv's empty feed under load dropped every id of the
        # page as unknown.
        waits: list[float] = []
        handler = _handler_with(MagicMock(), max_attempts=3, sleep=waits.append)
        handler.client.results = MagicMock(
            side_effect=[
                iter([]),
                iter([self._paper("1706.03762v7", "Attention", ["A. Vaswani"])]),
            ]
        )
        assert list(handler.fetch_metadata_batch(["1706.03762"])) == ["1706.03762"]
        assert handler.client.results.call_count == 2 and len(waits) == 1

    def test_an_empty_page_is_retried_up_to_the_attempt_limit(self) -> None:
        handler = _handler_with(MagicMock(), max_attempts=4, sleep=lambda _s: None)
        handler.client.results = MagicMock(side_effect=lambda _s: iter([]))
        with pytest.raises(arxiv_handler.ArxivPaperError, match="no entries"):
            handler.fetch_metadata_batch(["1706.03762"])
        assert handler.client.results.call_count == 4

    def test_a_page_still_empty_after_the_retries_raises(self) -> None:
        handler = _handler_with(MagicMock(), max_attempts=2, sleep=lambda _s: None)
        handler.client.results = MagicMock(side_effect=lambda _s: iter([]))
        with pytest.raises(arxiv_handler.ArxivPaperError, match="no entries"):
            handler.fetch_metadata_batch(["1706.03762"])
        assert handler.client.results.call_count == 2


class TestFetchSinglePaper:
    def test_an_empty_answer_is_asked_again(self) -> None:
        paper = TestFetchMetadataBatch._paper("2106.09685v2", "LoRA", ["E. Hu"])
        handler = _handler_with(MagicMock(), max_attempts=3, sleep=lambda _s: None)
        handler.client.results = MagicMock(side_effect=[iter([]), iter([paper])])
        assert handler.fetch_metadata("2106.09685").title == "LoRA"
        assert handler.client.results.call_count == 2

    def test_an_id_still_unanswered_after_the_retries_is_not_found(self) -> None:
        # An empty answer is asked again once, whatever the attempt limit (a
        # mistyped id should not wait through every backoff).
        handler = _handler_with(MagicMock(), max_attempts=4, sleep=lambda _s: None)
        handler.client.results = MagicMock(side_effect=lambda _s: iter([]))
        with pytest.raises(arxiv_handler.ArxivNotFoundError, match="2106.09685"):
            handler.fetch_metadata("2106.09685")
        assert handler.client.results.call_count == 2

    def test_a_transient_error_does_not_use_up_the_empty_answer_retry(self) -> None:
        import arxiv

        handler = _handler_with(MagicMock(), max_attempts=4, sleep=lambda _s: None)
        handler.client.results = MagicMock(
            side_effect=[
                arxiv.HTTPError("https://export.arxiv.org", 0, 429),
                iter([]),
                iter(
                    [TestFetchMetadataBatch._paper("2106.09685v2", "LoRA", ["E. Hu"])]
                ),
            ]
        )
        assert handler.fetch_metadata("2106.09685").title == "LoRA"
        assert handler.client.results.call_count == 3

    def test_a_download_after_the_metadata_looks_the_paper_up_once(
        self, monkeypatch, tmp_path
    ) -> None:
        from types import SimpleNamespace

        from scholar_lens.adapters.scholarly.paper_source import ArxivSource

        paper = SimpleNamespace(
            **vars(TestFetchMetadataBatch._paper("2106.09685v2", "LoRA", ["E. Hu"]))
        )
        paper.pdf_url = "https://arxiv.org/pdf/2106.09685v2"
        handler = _handler_with(MagicMock())
        handler.client.results = MagicMock(side_effect=lambda _s: iter([paper]))
        fetched: list[str] = []
        monkeypatch.setattr(
            handler, "_download", lambda url, path: (fetched.append(url), path.touch())
        )
        source = ArxivSource("2106.09685", handler=handler)
        source.fetch_metadata()
        path = source.download_pdf(tmp_path)
        assert path == tmp_path / "2106_09685" / "2106_09685.pdf"
        assert fetched == ["https://arxiv.org/pdf/2106.09685v2"]
        assert handler.client.results.call_count == 1


class _Response:
    def __init__(self, status: int, body: bytes = b"") -> None:
        self.status_code, self._body, self.headers = status, body, {}

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def raise_for_status(self) -> None:
        import requests

        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)  # type: ignore[arg-type]

    def iter_content(self, chunk_size: int) -> list[bytes]:
        return [self._body]

    @property
    def raw(self) -> Any:
        if not hasattr(self, "_raw"):
            body = [self._body]

            class Raw:
                def read1(self, amt: int, decode_content: bool = True) -> bytes:
                    return body.pop() if body else b""

            self._raw = Raw()
        return self._raw


@pytest.mark.parametrize("statuses,downloads", [([503, 200], True), ([404], False)])
def test_a_pdf_download_asks_again_only_after_a_transient_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, statuses: list[int], downloads: bool
) -> None:
    import requests

    answers = iter(_Response(s, b"%PDF-1.7 body") for s in statuses)
    calls: list[str] = []

    def get(url: str, **_: Any) -> _Response:
        calls.append(url)
        return next(answers)

    monkeypatch.setattr(arxiv_handler.requests, "get", get)
    handler = _handler_with(MagicMock())
    path = tmp_path / "p.pdf"
    if downloads:
        handler._download("https://arxiv.org/pdf/1", path)
        assert path.exists() and len(calls) == 2
    else:
        with pytest.raises(requests.HTTPError):
            handler._download("https://arxiv.org/pdf/1", path)
        assert len(calls) == 1


def test_a_pdf_download_asks_again_after_a_dropped_connection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import requests

    answers: list[Any] = [
        requests.ConnectionError("reset"),
        _Response(200, b"%PDF-1.7 x"),
    ]

    def get(url: str, **_: Any) -> _Response:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(arxiv_handler.requests, "get", get)
    path = tmp_path / "p.pdf"
    _handler_with(MagicMock())._download("https://arxiv.org/pdf/1", path)
    assert path.exists() and not answers
