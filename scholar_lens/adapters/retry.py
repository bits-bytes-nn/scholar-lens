"""The project's single retry policy for model and external-API calls.

The langchain-side botocore clients are configured with one attempt (see
``bedrock.chat_models``), so for them this decorator is the only layer that retries
(arXiv API calls are retried inside ``ArxivHandler`` and are denied here;
the Strands adapter bounds its own retries, see ``bedrock.strands_models``). Only known-transient failures are
retried — throttling, 5xx, timeouts, dropped connections — found anywhere in an
exception's cause chain; everything else fails fast, since it would fail the
same way again (bad request, missing permission, budget breach, invalid or
truncated output, programming errors).
"""

import logging
import random
from collections.abc import Callable
from typing import TYPE_CHECKING

import httpx
import requests
import tenacity
from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    ConnectTimeoutError,
    CredentialRetrievalError,
    EndpointConnectionError,
    LoginError,
    NoAuthTokenError,
    NoCredentialsError,
    PartialCredentialsError,
    ReadTimeoutError,
    SSOError,
    TokenRetrievalError,
)

from scholar_lens.domain.usage import TokenBudgetExceeded

if TYPE_CHECKING:
    from botocore.config import _RetryDict

logger = logging.getLogger(__name__)

MAX_RETRIES: int = 5
# A read timeout means a long generation ran past the client timeout; each
# retry repeats that whole (billable, untracked) call, so it gets one retry.
READ_TIMEOUT_MAX_ATTEMPTS: int = 2
RETRY_MAX_WAIT: int = 120
RETRY_MULTIPLIER: int = 30

# AWS error codes that mean "try again later".
_RETRYABLE_AWS_CODES: frozenset[str] = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ServiceUnavailable",
        "InternalServerException",
        "InternalFailure",
        "ModelNotReadyException",
        "ModelTimeoutException",
        "RequestTimeout",
        "RequestTimeoutException",
        "SlowDown",
    }
)

_TRANSIENT_BOTO_ERRORS = (
    ConnectionClosedError,
    ConnectTimeoutError,
    EndpointConnectionError,
    ReadTimeoutError,
)

# Deterministic failures matched by class name (so this leaf module needs no
# imports from the domain modules): a retry would fail the same way.
_NON_RETRYABLE_NAMES: frozenset[str] = frozenset(
    {
        "TokenBudgetExceeded",
        "ValidationError",
        "ValueError",
        "TypeError",
        "KeyError",
        "OutputParserException",
        "NotAPdfError",
        "NotTechnicalContentError",
        "NoPythonFilesError",
        "UnsafeUrlError",
        "ArxivNotFoundError",
        # ArxivHandler already retried the arXiv call; retrying again here
        # would multiply the attempts against a rate-limited API.
        "ArxivPaperError",
        "PaperSourceError",
        "OutputTruncatedError",
        # A certificate that fails verification fails the same way again.
        "SSLCertVerificationError",
    }
)

_TRANSIENT_HTTP_ERRORS = (
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
    requests.Timeout,
    requests.ConnectionError,
    TimeoutError,
    ConnectionError,
)
_MAX_CAUSE_DEPTH = 6


def _is_transient_status(status: int) -> bool:
    return status == 429 or status >= 500


def boto_retries(total_attempts: int) -> "_RetryDict":
    """botocore's ``retries`` setting for ``total_attempts`` requests in all
    (the first included). Its ``max_attempts`` key counts retries, not
    requests, so ``max_attempts: 1`` sends a request twice."""
    return {"mode": "standard", "total_max_attempts": total_attempts}


def aws_error_code(exc: ClientError) -> str:
    """The AWS error code of ``exc``, in the form the API documents
    (``AccessDeniedException``): an event stream names an exception event by
    its member name (``accessDeniedException``), which botocore raises as
    ``EventStreamError`` with that name as the code."""
    code = str(exc.response.get("Error", {}).get("Code", ""))
    return code[:1].upper() + code[1:]


def _classify(exc: BaseException) -> bool | None:
    """True/False for an exception this policy recognises, None otherwise."""
    names = {klass.__name__ for klass in type(exc).__mro__}
    if not names.isdisjoint(_NON_RETRYABLE_NAMES):
        return False
    if isinstance(exc, ClientError):
        status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0)
        return aws_error_code(exc) in _RETRYABLE_AWS_CODES or _is_transient_status(
            status
        )
    if isinstance(exc, _TRANSIENT_BOTO_ERRORS):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return _is_transient_status(exc.response.status_code)
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return _is_transient_status(exc.response.status_code)
    if isinstance(exc, _TRANSIENT_HTTP_ERRORS):
        return True
    return None


def _cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while (
        current is not None and current not in chain and len(chain) < _MAX_CAUSE_DEPTH
    ):
        chain.append(current)
        # The implicit context counts too: requests raises its SSLError
        # without ``from``, over the certificate failure. A fallback that
        # calls out runs outside the ``except`` of what it falls back from.
        current = current.__cause__ or current.__context__
    return chain


def is_transient_error(exc: BaseException) -> bool:
    """Whether ``exc`` is a known-transient failure (throttling, 5xx, timeout,
    dropped connection): the retry policy's predicate, also used by callers
    that poll or degrade instead of retrying.

    True only when the cause chain holds a known-transient error and no
    known-deterministic one (a wrapper such as ``RuntimeError(...) from
    ClientError`` is classified by what it wraps)."""
    verdicts = [_classify(link) for link in _cause_chain(exc)]
    if False in verdicts:
        return False
    return True in verdicts


# Credentials that are missing, expired or cannot be loaded (an SSO or login
# session that ran out mid-run): botocore raises these before any request.
CREDENTIAL_ERRORS: tuple[type[Exception], ...] = (
    NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    NoAuthTokenError,
    SSOError,
    LoginError,
)


def is_access_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an AWS refusal no retry or degraded result can fix
    (missing or expired credentials, permissions, a rejected request): a
    step that tolerates failures of optional work still raises it."""
    return any(
        isinstance(link, CREDENTIAL_ERRORS)
        or (isinstance(link, ClientError) and _classify(link) is False)
        for link in _cause_chain(exc)
    )


# AWS refusals of the caller itself (not of one request's content).
_DENIED_CODES: frozenset[str] = frozenset(
    {
        "AccessDenied",
        "AccessDeniedException",
        "UnauthorizedOperation",
        "UnrecognizedClientException",
        "ExpiredToken",
        "ExpiredTokenException",
        "InvalidClientTokenId",
        "InvalidSignatureException",
        "SignatureDoesNotMatch",
    }
)


def stops_the_run(exc: BaseException) -> bool:
    """Whether ``exc`` ends the run even inside optional work that degrades
    on a failed item (figure and code analysis): missing, expired or
    refused credentials, or a spent budget, anywhere in its cause chain. A
    refusal of one item's content (a ``ValidationException`` for an image)
    does not: every item would fail alike only for the caller's access."""
    for link in _cause_chain(exc):
        if isinstance(link, (*CREDENTIAL_ERRORS, TokenBudgetExceeded)):
            return True
        if isinstance(link, ClientError):
            if aws_error_code(link) in _DENIED_CODES:
                return True
    return False


def _should_stop(retry_state: tenacity.RetryCallState) -> bool:
    if retry_state.attempt_number >= MAX_RETRIES:
        return True
    outcome = retry_state.outcome
    error = outcome.exception() if outcome is not None and outcome.failed else None
    return (
        error is not None
        and retry_state.attempt_number >= READ_TIMEOUT_MAX_ATTEMPTS
        and any(isinstance(link, ReadTimeoutError) for link in _cause_chain(error))
    )


def backoff_wait(
    multiplier: float, cap: float, *, rng: random.Random | None = None
) -> Callable[[tenacity.RetryCallState], float]:
    """Exponential backoff with equal jitter: attempt ``n`` waits between half
    and all of ``min(multiplier * 2**(n-1), cap)``, so concurrent calls that
    were throttled together retry apart, also at the cap (tenacity's
    ``wait_exponential_jitter`` adds its jitter before the cap, so every wait
    at the cap is the same)."""
    draw = rng or random.Random()

    def wait(state: tenacity.RetryCallState) -> float:
        base = min(multiplier * 2 ** (state.attempt_number - 1), cap)
        return base * draw.uniform(0.5, 1.0)

    return wait


class RetryableBase:
    @staticmethod
    def _retry(operation_name: str) -> Callable:
        return tenacity.retry(
            wait=backoff_wait(RETRY_MULTIPLIER, RETRY_MAX_WAIT),
            stop=_should_stop,
            retry=tenacity.retry_if_exception(is_transient_error),
            before_sleep=lambda retry_state: logger.warning(
                "Retrying '%s' (attempt %d failed: %s). Waiting %.1fs",
                operation_name,
                retry_state.attempt_number,
                (
                    retry_state.outcome.exception()
                    if retry_state.outcome and retry_state.outcome.failed
                    else "unknown error"
                ),
                retry_state.next_action.sleep if retry_state.next_action else 0,
            ),
            reraise=True,
        )
