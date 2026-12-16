"""Tests for the RetryableBase retry predicate (which errors are retried)."""

from __future__ import annotations

import pytest

from scholar_lens.adapters.retry import is_transient_error


class _CustomValueError(ValueError):
    pass


class TestIsRetryable:
    def test_transient_errors_are_retried(self) -> None:
        assert is_transient_error(ConnectionError("reset")) is True
        assert is_transient_error(TimeoutError("slow")) is True

    def test_unknown_errors_are_not_retried(self) -> None:
        # Allow-list design: an unrecognised error would fail the same way again.
        assert is_transient_error(RuntimeError("profile lookup failed")) is False

    def test_wrapped_errors_are_classified_by_their_cause(self) -> None:
        from botocore.exceptions import ClientError

        def wrapped(code: str) -> RuntimeError:
            try:
                raise ClientError({"Error": {"Code": code}}, "Converse")
            except ClientError as e:
                try:
                    raise RuntimeError("LLM failed to analyze figure") from e
                except RuntimeError as outer:
                    return outer

        assert is_transient_error(wrapped("ThrottlingException")) is True
        assert is_transient_error(wrapped("ValidationException")) is False

    def test_http_status_errors(self) -> None:
        import httpx

        request = httpx.Request("GET", "https://example.com")

        def status_error(code: int) -> httpx.HTTPStatusError:
            return httpx.HTTPStatusError(
                "x", request=request, response=httpx.Response(code, request=request)
            )

        assert is_transient_error(status_error(503)) is True
        assert is_transient_error(status_error(429)) is True
        assert is_transient_error(status_error(404)) is False
        # The 5xx boundary, by status alone (no AWS code to go by).
        assert is_transient_error(status_error(500)) is True
        assert is_transient_error(status_error(599)) is True
        assert is_transient_error(status_error(499)) is False

    def test_arxiv_errors_are_not_retried_again(self) -> None:
        from scholar_lens.adapters.scholarly.arxiv import ArxivPaperError

        try:
            raise TimeoutError("slow")
        except TimeoutError as e:
            try:
                raise ArxivPaperError("arXiv fetch failed after retries") from e
            except ArxivPaperError as outer:
                assert is_transient_error(outer) is False

    def test_deterministic_errors_are_not_retried(self) -> None:
        assert is_transient_error(ValueError("bad")) is False
        assert is_transient_error(TypeError("bad")) is False
        assert is_transient_error(KeyError("missing")) is False

    def test_subclass_of_non_retryable_is_not_retried(self) -> None:
        # MRO-based match: a ValueError subclass is still terminal.
        assert is_transient_error(_CustomValueError("bad")) is False

    def test_token_budget_is_terminal(self) -> None:
        from scholar_lens.domain.usage import TokenBudgetExceeded

        assert is_transient_error(TokenBudgetExceeded("over")) is False

    def test_domain_rejections_are_terminal(self) -> None:
        from scholar_lens.adapters.http.url_guard import UnsafeUrlError
        from scholar_lens.adapters.scholarly.paper_source import NotAPdfError

        assert is_transient_error(NotAPdfError("nope")) is False
        assert is_transient_error(UnsafeUrlError("internal")) is False


class TestRetryPredicate:
    """Only transient failures are retried; deterministic ones fail fast."""

    @staticmethod
    def _client_error(code: str, status: int = 400):  # type: ignore[no-untyped-def]
        from botocore.exceptions import ClientError

        return ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
            "Converse",
        )

    @pytest.mark.parametrize(
        ("code", "status"),
        [
            ("ThrottlingException", 429),
            ("ServiceUnavailableException", 503),
            ("ModelNotReadyException", 429),
            ("InternalServerException", 500),
        ],
    )
    def test_transient_aws_errors_retried(self, code: str, status: int) -> None:
        from scholar_lens.adapters.retry import is_transient_error

        assert is_transient_error(self._client_error(code, status))

    @pytest.mark.parametrize(
        "code",
        ["AccessDeniedException", "ValidationException", "ResourceNotFoundException"],
    )
    def test_deterministic_aws_errors_not_retried(self, code: str) -> None:
        from scholar_lens.adapters.retry import is_transient_error

        assert not is_transient_error(self._client_error(code))

    def test_read_timeout_retried(self) -> None:
        from botocore.exceptions import ReadTimeoutError

        from scholar_lens.adapters.retry import is_transient_error

        assert is_transient_error(ReadTimeoutError(endpoint_url="https://bedrock"))


class TestRetryBudget:
    @pytest.fixture(autouse=True)
    def _no_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The backoff is capped by RETRY_MAX_WAIT, read when decorating.
        monkeypatch.setattr("scholar_lens.adapters.retry.RETRY_MAX_WAIT", 0)

    @staticmethod
    def _call_failing_with(error: BaseException) -> int:
        from scholar_lens.adapters.retry import RetryableBase

        calls = 0

        @RetryableBase._retry("test")
        def call() -> None:
            nonlocal calls
            calls += 1
            raise error

        with pytest.raises(type(error)):
            call()
        return calls

    def test_read_timeout_is_retried_once(self) -> None:
        from botocore.exceptions import ReadTimeoutError

        error = ReadTimeoutError(endpoint_url="https://bedrock")
        assert self._call_failing_with(error) == 2

    def test_other_transient_errors_use_the_full_budget(self) -> None:
        from scholar_lens.adapters.retry import MAX_RETRIES

        assert self._call_failing_with(ConnectionError("reset")) == MAX_RETRIES


def test_a_certificate_failure_is_not_transient() -> None:
    import ssl

    import requests

    from scholar_lens.adapters.retry import is_transient_error

    try:
        try:
            raise ssl.SSLCertVerificationError("certificate verify failed")
        except ssl.SSLCertVerificationError as e:
            raise requests.exceptions.SSLError("handshake") from e
    except requests.exceptions.SSLError as wrapped:
        assert not is_transient_error(wrapped)
    # As requests raises it: over the certificate failure, without ``from``.
    try:
        try:
            raise ssl.SSLCertVerificationError("certificate verify failed")
        except ssl.SSLCertVerificationError as e:
            raise requests.exceptions.SSLError(e)  # noqa: B904
    except requests.exceptions.SSLError as implicit:
        assert not is_transient_error(implicit)
    assert is_transient_error(requests.ConnectionError("reset"))


def test_access_errors_are_told_apart_from_throttling() -> None:
    from botocore.exceptions import ClientError

    from scholar_lens.adapters.retry import is_access_error

    def error(code: str, status: int) -> ClientError:
        return ClientError(
            {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
            "Converse",
        )

    assert is_access_error(error("AccessDeniedException", 403))
    assert not is_access_error(error("ThrottlingException", 429))
    assert not is_access_error(ValueError("bad JSON"))


def test_expired_or_missing_credentials_are_access_errors() -> None:
    from botocore.exceptions import NoCredentialsError, TokenRetrievalError

    from scholar_lens.adapters.retry import is_access_error, stops_the_run

    expired = TokenRetrievalError(provider="sso", error_msg="Token has expired")
    for error in (NoCredentialsError(), expired):
        wrapped = RuntimeError("figure analysis failed")
        wrapped.__cause__ = error
        assert is_access_error(wrapped) and stops_the_run(wrapped)


def test_only_the_callers_own_refusal_stops_optional_work() -> None:
    from botocore.exceptions import ClientError

    from scholar_lens.adapters.retry import stops_the_run
    from scholar_lens.domain.usage import TokenBudgetExceeded

    def error(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code}}, "Converse")

    assert stops_the_run(error("AccessDeniedException"))
    assert stops_the_run(error("ExpiredTokenException"))
    assert stops_the_run(TokenBudgetExceeded("spent"))
    # One image the model refuses: that figure stays unanalysed, the run goes on.
    assert not stops_the_run(error("ValidationException"))
    assert not stops_the_run(error("ThrottlingException"))
    assert not stops_the_run(ValueError("bad JSON"))


def test_the_backoff_spreads_concurrent_retries_also_at_the_cap() -> None:
    import random
    from unittest import mock

    from scholar_lens.adapters.retry import backoff_wait

    wait = backoff_wait(30, 120, rng=random.Random(7))

    def at(attempt: int) -> float:
        state = mock.Mock(attempt_number=attempt)
        return wait(state)

    first = [at(1) for _ in range(50)]
    capped = [at(5) for _ in range(50)]
    assert all(15 <= w <= 30 for w in first)
    assert all(60 <= w <= 120 for w in capped)
    # Throttled together, they do not retry together.
    assert len({round(w, 3) for w in capped}) > 40
    assert backoff_wait(30, 0)(mock.Mock(attempt_number=3)) == 0


def test_a_wrapper_raised_while_handling_a_throttle_is_retried() -> None:
    """A wrapper that says nothing itself is classified by the error it was
    raised over, chained or not."""
    from botocore.exceptions import ClientError

    throttle = ClientError(
        {
            "Error": {"Code": "ThrottlingException"},
            "ResponseMetadata": {"HTTPStatusCode": 429},
        },
        "Converse",
    )
    try:
        try:
            raise throttle
        except ClientError:
            raise RuntimeError("wrapped")  # noqa: B904 - the implicit chain under test
    except RuntimeError as wrapped:
        assert is_transient_error(wrapped) is True


@pytest.mark.parametrize(
    ("code", "transient", "stops"),
    [
        ("accessDeniedException", False, True),
        ("throttlingException", True, False),
        ("internalServerException", True, False),
        ("validationException", False, False),
    ],
)
def test_an_event_stream_error_is_classified_by_its_code(
    code: str, transient: bool, stops: bool
) -> None:
    # botocore raises an exception event of a stream as EventStreamError with
    # the event's member name (lower camel case) as the code.
    from botocore.exceptions import EventStreamError

    from scholar_lens.adapters.retry import (
        is_access_error,
        is_transient_error,
        stops_the_run,
    )

    error = EventStreamError({"Error": {"Code": code, "Message": "m"}}, "Invoke")
    assert is_transient_error(error) is transient
    assert stops_the_run(error) is stops
    assert is_access_error(error) is (not transient)


def test_every_listed_aws_code_is_classified() -> None:
    from botocore.exceptions import ClientError

    from scholar_lens.adapters.retry import (
        _DENIED_CODES,
        _RETRYABLE_AWS_CODES,
        stops_the_run,
    )

    def error(code: str) -> ClientError:
        return ClientError({"Error": {"Code": code, "Message": "m"}}, "Op")

    for code in _RETRYABLE_AWS_CODES:
        assert is_transient_error(error(code)), code
    for code in _DENIED_CODES:
        assert stops_the_run(error(code)) and not is_transient_error(error(code)), code


def test_a_requests_5xx_is_transient_and_a_4xx_is_not() -> None:
    import requests

    def http_error(status: int) -> requests.HTTPError:
        response = requests.Response()
        response.status_code = status
        return requests.HTTPError(str(status), response=response)

    assert is_transient_error(http_error(503))
    assert is_transient_error(http_error(429))
    assert not is_transient_error(http_error(404))


def test_boto_clients_count_requests_not_retries() -> None:
    # botocore's ``max_attempts`` counts retries (1 sends a request twice):
    # no client uses that key; boto_retries (or ``total_max_attempts``) does.
    import re
    from pathlib import Path

    from scholar_lens.adapters.retry import boto_retries

    assert boto_retries(1) == {"mode": "standard", "total_max_attempts": 1}
    root = Path(__file__).parents[2] / "scholar_lens"
    offenders = [
        str(path.relative_to(root))
        for path in root.rglob("*.py")
        if re.search(r"""["']max_attempts["']\s*:""", path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


@pytest.mark.parametrize("total", [1, 2, 3])
def test_boto_retries_sends_that_many_requests(
    total: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Counted on the installed botocore: each request answered 503, locally.
    import boto3
    from botocore.awsrequest import AWSResponse
    from botocore.config import Config
    from botocore.exceptions import ClientError

    from scholar_lens.adapters.retry import boto_retries

    client = boto3.Session(
        aws_access_key_id="x", aws_secret_access_key="y", region_name="us-east-1"
    ).client("sts", config=Config(retries=boto_retries(total)))
    sent: list[int] = []

    class _Raw:
        def stream(self, **kwargs: object) -> list[bytes]:
            return [b""]

    def respond(**kwargs: object) -> AWSResponse:
        sent.append(1)
        return AWSResponse("https://sts", 503, {}, _Raw())

    client.meta.events.register("before-send", respond)
    monkeypatch.setattr("time.sleep", lambda seconds: None)  # botocore's backoff
    with pytest.raises(ClientError):
        client.get_caller_identity()
    assert len(sent) == total
