import logging
import re
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import arxiv
import requests
import tenacity
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from scholar_lens.adapters.http.rate_limit import (
    ARXIV_RATE_LIMITER,
    ARXIV_RETRIES,
    RateLimiter,
    arxiv_retry_after_seconds,
    arxiv_retry_hold,
    is_retryable_status,
)
from scholar_lens.adapters.retry import is_transient_error
from scholar_lens.adapters.scholarly.pdf import arriving_chunks, save_pdf
from scholar_lens.domain.ids import normalize_arxiv_id
from scholar_lens.domain.titles import title_similarity, titles_match

# The only retry layer for arXiv API calls (the arxiv client itself makes one
# attempt): jittered backoff so a momentary 429 does not abort a whole job.
_ARXIV_FETCH_MAX_ATTEMPTS: int = 4
_ARXIV_FETCH_INITIAL_WAIT: int = 5
_ARXIV_FETCH_MAX_WAIT: int = 60
# (connect, read) timeouts for arXiv API and PDF requests; without them a stalled
# connection would hang a Batch job until its 3-hour limit.
_ARXIV_TIMEOUT: tuple[float, float] = (10.0, 60.0)


logger = logging.getLogger(__name__)


class _TimeoutAdapter(requests.adapters.HTTPAdapter):
    """Applies a default timeout to requests made by the arxiv client."""

    def send(self, request, **kwargs):  # type: ignore[no-untyped-def,override]
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = _ARXIV_TIMEOUT
        return super().send(request, **kwargs)


# The process-wide arXiv limiter (shared with the guide's arXiv page fetches),
# so the concurrent citation stage cannot fan out into an arXiv 429 storm.
_ARXIV_RATE_LIMITER = ARXIV_RATE_LIMITER


class ArxivPaperError(Exception):
    pass


class ArxivDownloadError(ArxivPaperError):
    pass


class ArxivNotFoundError(ArxivPaperError):
    pass


class _EmptyAnswerError(ArxivPaperError):
    """arXiv answered an id lookup with no entries: under load its API
    returns an empty feed for ids it knows, so this is retried."""


class ArxivMetadata(BaseModel):
    arxiv_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    authors: list[str] = Field(min_length=1)
    published: datetime
    updated: datetime
    abstract: str | None = None
    journal_ref: str | None = None
    primary_category: str | None = None
    categories: list[str] = Field(default_factory=list)
    doi: str | None = None
    pdf_url: HttpUrl | None = None

    def __repr__(self) -> str:
        return f"ArxivMetadata(arxiv_id='{self.arxiv_id}', title='{self.title}')"

    @field_validator("abstract", mode="before")
    @classmethod
    def clean_abstract(cls, v: str | None) -> str | None:
        if v:
            return " ".join(v.strip().split())
        return v

    @field_validator("doi", mode="before")
    @classmethod
    def generate_and_validate_doi(
        cls, v: str | None, info: ValidationInfo
    ) -> str | None:
        if v:
            return v

        arxiv_id = info.data.get("arxiv_id")
        # Only synthesise an arXiv DOI for genuine arXiv identifiers; generic
        # PDF-URL sources use a derived slug for which this is meaningless.
        # The arXiv DOI is deterministic (10.48550/arXiv.<id>), so we construct
        # it directly. A previous version made a doi.org round-trip "to validate"
        # on every metadata construction — wasteful and a 429/hang risk inside a
        # pydantic validator. The format is stable; no network call is needed.
        if normalize_arxiv_id(arxiv_id):
            clean_arxiv_id = re.sub(r"v\d+$", "", str(arxiv_id))
            return f"10.48550/arXiv.{clean_arxiv_id}"

        return None

    @field_validator("updated", mode="before")
    @classmethod
    def set_updated_if_missing(
        cls, v: datetime | None, info: ValidationInfo
    ) -> datetime:
        if v is not None:
            return v
        published = info.data.get("published")
        if published is not None:
            return published
        raise ValueError("Both 'updated' and 'published' are None")


def _transient_arxiv_error(exc: BaseException) -> bool:
    """Whether a wrapped arXiv failure may succeed when retried: a 429 or
    5xx, an empty page or a lookup answered with no entries (arXiv's API
    returns them under load; :meth:`ArxivHandler._retrying` may ask again
    after fewer of these), or a transient transport error. A 4xx or a
    malformed record is final."""
    if isinstance(exc, _EmptyAnswerError):
        return True
    if not isinstance(exc, ArxivPaperError) or isinstance(exc, ArxivNotFoundError):
        return False
    cause = exc.__cause__
    if isinstance(cause, arxiv.HTTPError):
        return is_retryable_status(cause.status)
    if isinstance(cause, arxiv.UnexpectedEmptyPageError):
        return True
    return cause is not None and is_transient_error(cause)


def _retry_arxiv(
    empty_retries: int | None,
) -> Callable[[tenacity.RetryCallState], bool]:
    """Whether a failed arXiv call is asked again: a transient error up to
    the attempt limit, an empty answer at most ``empty_retries`` times
    (None: like a transient error). The other errors do not use them up."""
    empties = 0

    def retry(state: tenacity.RetryCallState) -> bool:
        nonlocal empties
        error = state.outcome.exception() if state.outcome else None
        if error is None:
            return False
        if isinstance(error, _EmptyAnswerError) and empty_retries is not None:
            empties += 1
            return empties <= empty_retries
        return _transient_arxiv_error(error)

    return retry


class ArxivHandler:
    DEFAULT_PAGE_SIZE: int = 100

    def __init__(
        self,
        *,
        client: arxiv.Client | None = None,
        rate_limiter: RateLimiter | None = None,
        page_size: int = DEFAULT_PAGE_SIZE,
        max_attempts: int = _ARXIV_FETCH_MAX_ATTEMPTS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """No request is made until a method is called.

        Args:
            client: The arXiv API client (default: one with timeouts and no
                pacing or retries of its own).
            rate_limiter: Paces every arXiv request (default: the process-wide
                arXiv limiter).
            page_size: Ids per metadata request.
            max_attempts: Attempts per API call before its error is raised.
            sleep: Waits between those attempts.
        """
        self.page_size = page_size
        self._limiter = _ARXIV_RATE_LIMITER if rate_limiter is None else rate_limiter
        self._max_attempts = max_attempts
        self._sleep = sleep
        self.client = self._default_client(page_size) if client is None else client

    @staticmethod
    def _default_client(page_size: int) -> arxiv.Client:
        # Pacing is the rate limiter's job; the client's own per-instance delay
        # would only add to it.
        client = arxiv.Client(page_size=page_size, delay_seconds=0, num_retries=0)
        session = getattr(client, "_session", None)
        if isinstance(session, requests.Session):
            adapter = _TimeoutAdapter()
            session.mount("https://", adapter)
            session.mount("http://", adapter)
        return client

    def download_paper(
        self,
        arxiv_id: str,
        papers_dir: Path,
        *,
        folder: str | None = None,
        metadata: ArxivMetadata | None = None,
    ) -> Path:
        """Download the PDF into ``papers_dir/<folder>`` (default: the resolved,
        versioned id). ``metadata`` (from :meth:`fetch_metadata`) with a PDF
        link saves the lookup of the paper."""
        try:
            if metadata is not None and metadata.pdf_url is not None:
                pdf_url, short_id = str(metadata.pdf_url), metadata.arxiv_id
            else:
                paper = self._fetch_single_paper(arxiv_id)
                pdf_url, short_id = str(paper.pdf_url), paper.get_short_id()
            safe_id = folder or re.sub(r"[./]", "_", short_id)
            paper_dir = papers_dir / safe_id
            paper_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = paper_dir / f"{safe_id}.pdf"
            self._download(pdf_url, pdf_path)
            logger.info("Successfully downloaded PDF to: '%s'", pdf_path)
            return pdf_path
        except ArxivNotFoundError:
            raise
        except Exception as e:
            raise ArxivDownloadError(
                f"Failed to download paper '{arxiv_id}': {str(e)}"
            ) from e

    def _download(self, url: str, pdf_path: Path) -> None:
        """Stream the PDF with timeouts and a size cap (``urlretrieve``, used
        by the arxiv library, has neither), paced by the arXiv rate limiter;
        an error's Retry-After (capped) holds later arXiv requests."""
        for attempt in range(ARXIV_RETRIES + 1):
            self._limiter.acquire()
            try:
                response = requests.get(
                    url,
                    stream=True,
                    timeout=_ARXIV_TIMEOUT,
                    # Uncompressed: a gzip stream could hold a read past the
                    # deadline while it decodes nothing (a PDF is compressed).
                    headers={"Accept-Encoding": "identity"},
                )
            except (requests.ConnectionError, requests.Timeout) as e:
                # A dropped connection or a timeout before the answer: asked
                # again through the limiter, as a 5xx is.
                if attempt == ARXIV_RETRIES:
                    raise
                self._limiter.penalize(arxiv_retry_hold(e, attempt))
                logger.info("'%s' failed (%s); asking arXiv again.", url, e)
                continue
            with response:
                try:
                    response.raise_for_status()
                except requests.HTTPError as e:
                    # A 429 or 5xx is asked again through the limiter, as the
                    # other arXiv fetches are; anything else fails now.
                    if (
                        is_retryable_status(response.status_code)
                        and attempt < ARXIV_RETRIES
                    ):
                        self._limiter.penalize(arxiv_retry_hold(e, attempt))
                        logger.info(
                            "'%s' answered %d; asking arXiv again.",
                            url,
                            response.status_code,
                        )
                        continue
                    # The last 429 or 5xx holds later requests too (a 5xx
                    # without a Retry-After gets the server-error hold); a
                    # 404 holds nothing.
                    self._limiter.penalize(
                        arxiv_retry_hold(e, attempt)
                        if is_retryable_status(response.status_code)
                        else arxiv_retry_after_seconds(e)
                    )
                    raise
                save_pdf(
                    arriving_chunks(response),
                    pdf_path,
                    source=url,
                    declared_length=response.headers.get("Content-Length"),
                )
                return

    def fetch_metadata(self, arxiv_id: str) -> ArxivMetadata:
        paper = self._fetch_single_paper(arxiv_id)
        try:
            metadata = self._paper_to_metadata(paper)
        except Exception as e:
            logger.error(
                "Failed to process metadata for arXiv ID: '%s': %s", arxiv_id, str(e)
            )
            raise ArxivPaperError(f"Could not process metadata for '{arxiv_id}'") from e
        logger.info("Successfully fetched metadata for arXiv ID: '%s'", arxiv_id)
        return metadata

    def fetch_metadata_batch(self, arxiv_ids: list[str]) -> dict[str, ArxivMetadata]:
        """Metadata of the papers in ``arxiv_ids``, keyed by the id without
        its version, one API request per page of ids. An id arXiv does not
        know is absent from the result; a request that still fails after the
        retries raises ``ArxivPaperError``, and so does one arXiv still
        answers with no entries at all (an empty feed is its answer under
        load, not "none of these exist")."""
        unique = list(dict.fromkeys(re.sub(r"v\d+$", "", i) for i in arxiv_ids))
        found: dict[str, ArxivMetadata] = {}
        for start in range(0, len(unique), self.page_size):
            chunk = unique[start : start + self.page_size]
            search = arxiv.Search(id_list=chunk, max_results=len(chunk))
            label = f"metadata of {len(chunk)} id(s)"
            for paper in self._retrying(label)(self._results_once, search, label):
                try:
                    metadata = self._paper_to_metadata(paper)
                except ValidationError as e:  # one bad record, not the page
                    logger.warning("Unusable arXiv record '%s': %s", paper, e)
                    continue
                found[re.sub(r"v\d+$", "", metadata.arxiv_id)] = metadata
        return found

    def _results_once(self, search: arxiv.Search, label: str) -> list[arxiv.Result]:
        self._limiter.acquire()
        try:
            results = list(self.client.results(search))
        except Exception as e:
            self._limiter.penalize(arxiv_retry_after_seconds(e))
            raise ArxivPaperError(f"arXiv {label} failed: {e}") from e
        if not results and search.id_list:
            raise _EmptyAnswerError(f"arXiv answered the {label} with no entries.")
        return results

    def _fetch_single_paper(self, arxiv_id: str) -> arxiv.Result:
        """The paper's record; an id arXiv still answers with no entries
        after the retries is :class:`ArxivNotFoundError`."""
        try:
            # One id answered with no entries is mostly an id that does not
            # exist (under load arXiv answers a known one on the next ask):
            # asked once more. A whole batch's empty feed is load.
            return self._retrying(f"'{arxiv_id}'", empty_retries=1)(
                self._fetch_single_paper_once, arxiv_id
            )
        except _EmptyAnswerError as e:
            raise ArxivNotFoundError(
                f"Paper not found for arXiv ID: '{arxiv_id}'"
            ) from e

    def _retrying(
        self, label: str, *, empty_retries: int | None = None
    ) -> tenacity.Retrying:
        # Retry transient API errors (HTTP 429 etc.) with jittered backoff, but
        # never retry a genuine "not found" — that is terminal.
        return tenacity.Retrying(
            wait=tenacity.wait_exponential_jitter(
                multiplier=_ARXIV_FETCH_INITIAL_WAIT, max=_ARXIV_FETCH_MAX_WAIT
            ),
            stop=tenacity.stop_after_attempt(self._max_attempts),
            # Retry transient API errors but NOT a genuine "not found"
            # (ArxivNotFoundError subclasses ArxivPaperError, so exclude it).
            retry=_retry_arxiv(empty_retries),
            before_sleep=lambda s: logger.warning(
                "arXiv fetch for %s failed (attempt %d); retrying...",
                label,
                s.attempt_number,
            ),
            sleep=self._sleep,
            reraise=True,
        )

    def _fetch_single_paper_once(self, arxiv_id: str) -> arxiv.Result:
        self._limiter.acquire()
        try:
            search = arxiv.Search(id_list=[arxiv_id])
            return next(self.client.results(search))
        except StopIteration as e:
            # Retried: arXiv's API answers a known id with no entries under load.
            raise _EmptyAnswerError(
                f"arXiv answered '{arxiv_id}' with no entries."
            ) from e
        except Exception as e:
            self._limiter.penalize(arxiv_retry_after_seconds(e))
            raise ArxivPaperError(
                f"An unexpected error occurred while fetching '{arxiv_id}': {e}"
            ) from e

    @staticmethod
    def _paper_to_metadata(paper: arxiv.Result) -> ArxivMetadata:
        author_names = [author.name.strip() for author in paper.authors if author.name]

        return ArxivMetadata(
            arxiv_id=paper.get_short_id(),
            title=paper.title,
            authors=author_names,
            published=paper.published,
            updated=paper.updated,
            abstract=paper.summary,
            journal_ref=paper.journal_ref,
            primary_category=paper.primary_category,
            categories=paper.categories or [],
            doi=paper.doi,
            pdf_url=HttpUrl(paper.pdf_url) if paper.pdf_url else None,
        )

    def search_by_title(self, title: str, max_results: int = 10) -> str | None:
        """The arXiv id of the paper titled ``title`` (the closest passing
        title), or None when no query found one.

        Raises:
            ArxivPaperError: Every query failed, so "no match" is unknown
                (as :meth:`search` raises).
        """
        queries_to_try = [f'ti:"{title}"']
        if "-" in title:
            queries_to_try.append(f'ti:"{title.replace("-", " ")}"')

        errors: list[Exception] = []
        for query in queries_to_try:
            try:
                self._limiter.acquire()
                search = arxiv.Search(query=query, max_results=max_results)
                # The closest matching title, not the first: a survey or a
                # "Revisited" follow-up may be listed before the paper itself.
                best: tuple[float, str] | None = None
                for paper in self.client.results(search):
                    if titles_match(title, paper.title):
                        similarity = title_similarity(title, paper.title)
                        if similarity == 1.0:
                            return paper.get_short_id()
                        if best is None or similarity > best[0]:
                            best = (similarity, paper.get_short_id())
                if best is not None:
                    return best[1]
            except Exception as e:
                self._limiter.penalize(arxiv_retry_after_seconds(e))
                logger.warning("Search query '%s' failed: %s", query, e)
                errors.append(e)
                continue

        if len(errors) == len(queries_to_try):
            raise ArxivPaperError(
                f"arXiv title search for '{title}' failed: {errors[-1]}"
            ) from errors[-1]
        logger.warning("No confident title match found for: '%s'", title)
        return None

    def search(self, query: str, max_results: int) -> list[ArxivMetadata]:
        """Papers matching an arXiv API query (``all:``/``ti:`` syntax or
        free text), most relevant first. One attempt at the shared pace: a
        failure raises ``ArxivPaperError`` for the caller to record."""
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        return self._collect(search, label=f"search '{query}'")

    def _collect(self, search: arxiv.Search, *, label: str) -> list[ArxivMetadata]:
        self._limiter.acquire()
        try:
            return [self._paper_to_metadata(p) for p in self.client.results(search)]
        except Exception as e:
            self._limiter.penalize(arxiv_retry_after_seconds(e))
            raise ArxivPaperError(f"arXiv {label} failed: {e}") from e
