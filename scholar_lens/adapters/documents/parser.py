import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import re
from collections.abc import Coroutine, Sequence
from pathlib import Path
from typing import Any, Self

import boto3
import httpx
import pymupdf
import tenacity
from bs4 import BeautifulSoup, Tag
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from scholar_lens.adapters.bedrock.chat_models import BedrockLanguageModelFactory
from scholar_lens.adapters.bedrock.prompts.extraction import FigureAnalysisPrompt
from scholar_lens.adapters.documents.html import (
    extract_text_from_html,
    preserve_listing_spaces,
)
from scholar_lens.adapters.documents.images import is_svg, svg_to_png
from scholar_lens.adapters.http.pinned_transport import PinnedAsyncHTTPTransport
from scholar_lens.adapters.http.rate_limit import (
    ARXIV_ASSET_LIMITER,
    ARXIV_RATE_LIMITER,
    ARXIV_RETRIES,
    MAX_RETRY_AFTER_SECONDS,
    RateLimiter,
    arxiv_asset_penalty,
    arxiv_retry_after_seconds,
    arxiv_retry_hold,
    is_retryable_status,
    parse_retry_after,
)
from scholar_lens.adapters.http.url_guard import UnsafeUrlError
from scholar_lens.adapters.retry import (
    RetryableBase,
    is_transient_error,
    stops_the_run,
)
from scholar_lens.domain.constants import (
    AppConstants,
    EnvVars,
    LanguageModelId,
    LocalPaths,
)
from scholar_lens.domain.ids import is_arxiv_host
from scholar_lens.domain.paper.models import Content, Figure
from scholar_lens.domain.urls import join_url
from scholar_lens.domain.usage_context import staged

logger = logging.getLogger(__name__)

DEFAULT_RESIZE_QUALITY: int = 85
DEFAULT_TIMEOUT: int = 60
MAX_IMAGE_SIZE_BYTES: int = 5242880
# Resize fallback loop tuning: once JPEG quality bottoms out, shrink dimensions
# by RESIZE_SCALE_FACTOR per pass and give up below MIN_RESIZE_DIMENSION px.
MIN_RESIZE_QUALITY: int = 10
RESIZE_QUALITY_STEP: int = 10
RESIZE_SCALE_FACTOR: float = 0.8
MIN_RESIZE_DIMENSION: int = 100
# A parse yielding less text than this is treated as failed (e.g. an arXiv
# "conversion failed" page or an empty document-parse response).
MIN_PARSED_TEXT_CHARS: int = 500


class ParserError(Exception):
    pass


class ContentParseError(ParserError):
    pass


class FigureParseError(ParserError):
    pass


def failure_reason(error: BaseException) -> str:
    """The innermost message of ``error``'s cause chain: why a parser
    failed ("Failed to fetch HTML from '…': HTTP 429"), for a run note."""
    reason = str(error)
    seen: BaseException | None = error
    while seen is not None:
        if str(seen):
            reason = str(seen)
        seen = seen.__cause__
        if isinstance(seen, httpx.HTTPError):
            break
    return reason


# Vision calls in flight at once while a paper's figures are analysed: every
# figure at once would meet Bedrock's throttle in a burst.
FIGURE_ANALYSIS_CONCURRENCY = 5


async def _bounded(tasks: Sequence[Coroutine[Any, Any, Figure]]) -> list[Any]:
    """``asyncio.gather(..., return_exceptions=True)`` of ``tasks``, at most
    ``FIGURE_ANALYSIS_CONCURRENCY`` running at a time."""
    slots = asyncio.Semaphore(FIGURE_ANALYSIS_CONCURRENCY)

    async def run(task: Coroutine[Any, Any, Figure]) -> Figure:
        async with slots:
            return await task

    return await asyncio.gather(*(run(t) for t in tasks), return_exceptions=True)


class FigureReader(RetryableBase):
    """Reads a figure's image and has the vision model describe it."""

    @classmethod
    @staged("figures")
    async def from_llm(
        cls,
        figure_analyser: Runnable,
        figure_id: str,
        path: str,
        caption: str | None = None,
    ) -> Figure:
        try:
            image_data = await cls._get_image_data(path)
        except FigureParseError as e:
            logger.warning("Failed to get image data for figure '%s': %s", figure_id, e)
            return Figure(figure_id=figure_id, path=path, caption=caption)
        try:
            analysis = await cls._analyse(figure_analyser, caption, image_data)
        except Exception as e:
            if stops_the_run(e):
                raise
            # Retries exhausted, or the model refused the image: the figure (and
            # its caption) still belongs in the post, unanalysed (the pipeline
            # notes unanalysed figures on the PR).
            kind = "transient" if is_transient_error(e) else "model"
            logger.warning(
                "Figure '%s' left unanalysed (%s error): %s", figure_id, kind, e
            )
            return Figure(figure_id=figure_id, path=path, caption=caption)
        return Figure(
            figure_id=figure_id, path=path, caption=caption, analysis=analysis
        )

    @staticmethod
    @RetryableBase._retry("figure_analysing")
    async def _analyse(
        figure_analyser: Runnable, caption: str | None, image_data: str
    ) -> str:
        return await figure_analyser.ainvoke(
            {"caption": caption, "image_data": image_data}
        )

    @staticmethod
    async def _get_image_data(path: str) -> str:
        image_bytes: bytes

        if path.startswith(("http://", "https://")):
            # Figure URLs come from untrusted page content: the pinned
            # transport validates every hop against the SSRF guard. arXiv's
            # figures keep arXiv's pace for static files.
            arxiv = is_arxiv_host(path)
            try:
                if arxiv:
                    await ARXIV_ASSET_LIMITER.acquire_async()
                async with httpx.AsyncClient(
                    timeout=DEFAULT_TIMEOUT, transport=PinnedAsyncHTTPTransport()
                ) as client:
                    response = await client.get(path)
                    response.raise_for_status()
                    image_bytes = response.content
            except UnsafeUrlError as e:
                raise FigureParseError(f"Unsafe image URL '{path}': {e}") from e
            except httpx.HTTPError as e:
                if arxiv and isinstance(e, httpx.HTTPStatusError):
                    arxiv_asset_penalty(arxiv_retry_after_seconds(e))
                raise FigureParseError(f"HTTP error for image '{path}': {e}") from e
        else:
            try:
                with open(path, "rb") as f:
                    image_bytes = f.read()
            except OSError as e:
                raise FigureParseError(f"Failed to read file '{path}': {e}") from e

        # Vector figures are rasterized first (the vision model takes bitmaps).
        if is_svg(image_bytes):
            try:
                # Off the event loop: the render waits on a child process.
                image_bytes = await asyncio.to_thread(svg_to_png, image_bytes)
            except (ValueError, UnicodeDecodeError) as e:
                raise FigureParseError(f"Could not render SVG '{path}': {e}") from e
        # Normalise to JPEG so the data URI's declared "image/jpeg" media type is
        # always accurate (figures may be PNG/WebP/etc.); then resize if needed.
        image_bytes = FigureReader._to_jpeg(image_bytes)
        processed_bytes = FigureReader._resize_if_needed(image_bytes)
        return base64.b64encode(processed_bytes).decode("utf-8")

    @staticmethod
    def _to_jpeg(image_bytes: bytes) -> bytes:
        """Re-encode any supported image to JPEG; pass bytes through unchanged if
        decoding fails (the downstream model still sniffs the real bytes)."""
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:
                rgb = (
                    opened.convert("RGB")
                    if opened.mode in ("RGBA", "P", "LA", "CMYK")
                    else opened
                )
                buffer = io.BytesIO()
                rgb.save(buffer, format="JPEG", quality=DEFAULT_RESIZE_QUALITY)
                return buffer.getvalue()
        except Exception as e:  # noqa: BLE001 - keep original bytes on any decode error
            logger.warning("Could not re-encode image to JPEG: %s", e)
            return image_bytes

    @staticmethod
    def _resize_if_needed(image_bytes: bytes, max_iterations: int = 20) -> bytes:
        if len(image_bytes) <= MAX_IMAGE_SIZE_BYTES:
            return image_bytes

        logger.info(
            "Image size (%.2f MB) exceeds limit. Resizing...",
            len(image_bytes) / (1024 * 1024),
        )
        try:
            img: Image.Image = Image.open(io.BytesIO(image_bytes))

            if img.mode in ("RGBA", "P", "CMYK"):
                img = img.convert("RGB")

            quality = DEFAULT_RESIZE_QUALITY
            iteration = 0

            while iteration < max_iterations:
                buffer = io.BytesIO()
                img.save(buffer, format="JPEG", quality=quality)

                if len(buffer.getvalue()) <= MAX_IMAGE_SIZE_BYTES:
                    resized_bytes = buffer.getvalue()
                    logger.info(
                        "Image successfully resized to %.2f MB after %d iterations.",
                        len(resized_bytes) / (1024 * 1024),
                        iteration + 1,
                    )
                    return resized_bytes

                if quality <= MIN_RESIZE_QUALITY:
                    new_width = int(img.width * RESIZE_SCALE_FACTOR)
                    new_height = int(img.height * RESIZE_SCALE_FACTOR)
                    if (
                        new_width < MIN_RESIZE_DIMENSION
                        or new_height < MIN_RESIZE_DIMENSION
                    ):
                        raise FigureParseError(
                            "Cannot resize image below 5MB limit even at minimum size"
                        )
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    quality = DEFAULT_RESIZE_QUALITY
                else:
                    quality -= RESIZE_QUALITY_STEP

                iteration += 1

            raise FigureParseError(
                f"Failed to resize image below 5MB limit after {max_iterations} iterations"
            )

        except FigureParseError:
            raise
        except Exception as e:
            logger.error(
                "Failed to resize image due to unexpected error: %s",
                e,
                exc_info=True,
            )
            raise FigureParseError(f"Image resizing failed: {e}") from e


class HTMLParseResult(BaseModel):
    content: Content
    figures: list[Figure] = Field(default_factory=list)


# parsed.json records the PDF it was made from (sha256 of the file).
_PDF_HASH_KEY = "pdf_sha256"


class Region(BaseModel):
    model_config = ConfigDict(frozen=True)
    page: int = Field(gt=0)
    coordinates: Sequence[dict[str, float]]

    @field_validator("coordinates")
    @classmethod
    def validate_coordinates(
        cls, v: Sequence[dict[str, float]]
    ) -> Sequence[dict[str, float]]:
        if len(v) < 4 or not all("x" in p and "y" in p for p in v):
            raise ValueError("Coordinates must be at least 4 points with x and y")
        return v


class BaseParser:
    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """No request is made until the parser is used.

        Args:
            timeout: Seconds per HTTP request of the default client.
            http_client: The HTTP client (default: one made on first use, without
                redirects); the parser closes it on exit.
        """
        self.timeout = timeout
        self._async_client: httpx.AsyncClient | None = http_client

    @property
    def async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=False
            )
        return self._async_client

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()


class RichParser(BaseParser):
    def __init__(
        self,
        figure_analysis_model_id: LanguageModelId,
        boto_session: boto3.Session,
        timeout: int = DEFAULT_TIMEOUT,
        callbacks: list[Any] | None = None,
        *,
        figure_analyser: Runnable | None = None,
        **kwargs: Any,
    ) -> None:
        """No request is made until the parser is used.

        Args:
            figure_analysis_model_id: The model that describes figures.
            boto_session: The Bedrock session for that model.
            timeout: Seconds per HTTP request of the default client.
            callbacks: LangChain callbacks of the figure analysis (token usage).
            figure_analyser: The figure-analysis chain (default: built from the
                model on first use, so constructing a parser calls no service).
            **kwargs: Passed on to the base parser (``http_client``, and
                ``rate_limiter`` for the HTML parser).
        """
        super().__init__(timeout=timeout, **kwargs)
        self._figure_analysis_model_id = figure_analysis_model_id
        self._boto_session = boto_session
        self._callbacks = callbacks
        self._figure_analyser = figure_analyser

    @property
    def figure_analyser(self) -> Runnable:
        if self._figure_analyser is None:
            self._figure_analyser = self._initialize_chain(
                self._figure_analysis_model_id, self._boto_session, self._callbacks
            )
        return self._figure_analyser

    @staticmethod
    def _initialize_chain(
        model_id: LanguageModelId,
        boto_session: boto3.Session,
        callbacks: list[Any] | None = None,
    ) -> Runnable:
        llm_factory = BedrockLanguageModelFactory(boto_session=boto_session)
        figure_analyser_llm = llm_factory.get_model(
            model_id, temperature=0.0, callbacks=callbacks
        )

        return (
            FigureAnalysisPrompt.get_prompt() | figure_analyser_llm | StrOutputParser()
        )


class HTMLParser(BaseParser):
    def __init__(
        self,
        timeout: int = DEFAULT_TIMEOUT,
        *,
        http_client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        """No request is made until the parser is used.

        Args:
            timeout: Seconds per HTTP request of the default client.
            http_client: The HTTP client (see :class:`BaseParser`).
            rate_limiter: Paces the arXiv HTML requests (default: the
                process-wide arXiv limiter).
        """
        super().__init__(timeout, http_client=http_client)
        self.url: str | None = None
        self._limiter = ARXIV_RATE_LIMITER if rate_limiter is None else rate_limiter

    async def parse(self, arxiv_id: str, extract_text: bool = True) -> HTMLParseResult:
        html_content, _ = await self._fetch_html(arxiv_id)
        soup = BeautifulSoup(preserve_listing_spaces(html_content), "html.parser")
        return HTMLParseResult(content=self._extract_content(soup, extract_text))

    @staticmethod
    def _extract_content(soup: BeautifulSoup, extract_text: bool) -> Content:
        for selector in [".ltx_page_main", "body"]:
            if content_tag := soup.select_one(selector):
                content_str = str(content_tag)
                text = (
                    extract_text_from_html(content_str) if extract_text else content_str
                )
                return Content(text=text)
        return Content()

    async def _fetch_html(self, arxiv_id: str) -> tuple[str, str]:
        """The paper's arXiv HTML rendering and its URL. Only arxiv.org/html:
        ar5iv answers a figure it lost with a "NO IMAGE AVAILABLE" PNG (HTTP
        200), so a paper without an arXiv HTML version is read from its PDF."""
        url = f"{AppConstants.External.ARXIV_HTML.value}/{arxiv_id}"
        html = await self._fetch_html_from_url(url)
        # A failed conversion still answers 200 with a stub ("See pages
        # 1-last of main.pdf").
        if _readable_chars(html) < MIN_PARSED_TEXT_CHARS:
            raise ContentParseError(f"'{url}' has almost no text")
        return html, url

    async def _fetch_html_from_url(self, url: str) -> str:
        """Fetch an arXiv HTML page, paced by the process-wide arXiv rate
        limiter; an error's Retry-After (capped) holds later arXiv requests,
        and a 429 or 5xx is asked again :data:`ARXIV_RETRIES` times through
        the limiter before the caller falls back to the PDF."""
        for attempt in range(ARXIV_RETRIES + 1):
            await self._limiter.acquire_async()
            try:
                response = await self.async_client.get(url)
                response.raise_for_status()
                return response.text
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                if is_retryable_status(status) and attempt < ARXIV_RETRIES:
                    self._limiter.penalize(arxiv_retry_hold(e, attempt))
                    logger.info("'%s' answered %d; asking arXiv again.", url, status)
                    continue
                # The last 429 or 5xx holds later arXiv requests too (as the
                # PDF download does); a 404 holds nothing.
                self._limiter.penalize(
                    arxiv_retry_hold(e, attempt)
                    if is_retryable_status(status)
                    else arxiv_retry_after_seconds(e)
                )
                raise ContentParseError(
                    f"Failed to fetch HTML from '{url}': HTTP {status}"
                ) from e
            except httpx.HTTPError as e:
                raise ContentParseError(
                    f"Failed to fetch HTML from '{url}': {e}"
                ) from e
        raise AssertionError("unreachable")


class HTMLRichParser(RichParser, HTMLParser):
    async def parse(self, arxiv_id: str, extract_text: bool = True) -> HTMLParseResult:
        try:
            html_content, base_url = await self._fetch_html(arxiv_id)
            self.url = base_url
            soup = BeautifulSoup(preserve_listing_spaces(html_content), "html.parser")

            figures = await self._extract_figures(soup)
            content = self._extract_content(soup, extract_text)
            if extract_text and len(content.text) < MIN_PARSED_TEXT_CHARS:
                raise ContentParseError(
                    f"HTML rendering has only {len(content.text)} characters of text."
                )

            logger.info("Extracted %d characters from HTML", len(content.text))
            logger.info("Extracted %d figures from HTML", len(figures))

            return HTMLParseResult(content=content, figures=figures)

        except ContentParseError as e:
            raise ParserError(f"Failed to parse HTML for arXiv ID: '{arxiv_id}'") from e

    def _construct_figure_url(self, img_src: str) -> str | None:
        """``img_src`` resolved against the page URL; None for a source
        ``urllib`` cannot parse (the figure is skipped)."""
        if not self.url:
            raise ParserError(
                "Base URL for the paper is not set. Cannot construct absolute figure URL."
            )

        # Resolve against the page URL per RFC 3986 — never concatenate. arXiv
        # serves '.../html/<id>' (no trailing slash) with version-prefixed
        # relative srcs ('<id>v1/Media/x.png'), so appending yields a doubled id
        # segment that 404s, and a 404 here silently strips every figure from
        # the model's context (see attach_figure_context).
        return join_url(self.url, img_src)

    async def _extract_figures(self, soup: BeautifulSoup) -> list[Figure]:
        # Every image the text extraction turns into a marker: bitmaps and SVG
        # <object> panels alike, including the second panel of a figure and
        # figures nested inside another figure.
        root = soup.select_one(".ltx_page_main") or soup
        figure_tasks: list[Coroutine[Any, Any, Figure]] = []
        seen_urls: set[str] = set()
        for media in root.select(_FIGURE_MEDIA):
            src = media.get("data" if media.name == "object" else "src")
            if not isinstance(src, str) or not src or src.lower().startswith("data:"):
                continue
            url = self._construct_figure_url(src)
            if url is None or url in seen_urls:
                continue
            seen_urls.add(url)
            figure_tasks.append(
                FigureReader.from_llm(
                    self.figure_analyser,
                    str(len(figure_tasks)),
                    url,
                    figure_caption(media),
                )
            )
        return _completed_figures(await _bounded(figure_tasks))


def _completed_figures(results: Sequence[Figure | BaseException]) -> list[Figure]:
    figures = []
    for result in results:
        if isinstance(result, BaseException):
            if stops_the_run(result):
                raise result
            logger.warning("Figure extraction failed: %s", result)
            continue
        figures.append(result)
    return figures


def _readable_chars(html: str) -> int:
    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one(".ltx_page_main") or soup.body or soup
    return len(root.get_text(" ", strip=True))


_FIGURE_MEDIA = 'img.ltx_graphics, .ltx_figure img, object[type="image/svg+xml"]'


def _own_caption(figure: Tag, media: Tag) -> Tag | None:
    """The caption of ``figure`` that belongs to ``media``: the figure's own
    caption, or, when one LaTeXML figure holds several captioned figures
    (``\\includegraphics; \\caption; \\includegraphics; \\caption``), the
    first of its captions after the image."""
    captions = figure.find_all("figcaption", recursive=False)
    if len(captions) <= 1:
        return captions[0] if captions else None
    following = media.find_next("figcaption")
    return following if following in captions else captions[-1]


def figure_caption(media: Tag) -> str:
    """Caption text for an image: its nearest captioned figure, with the
    enclosing figure's caption first when that one is only a sub-caption
    ("(a) ..."); else the image's alt text."""
    parts: list[str] = []
    for figure in media.find_parents("figure"):
        caption = _own_caption(figure, media)
        if caption is None:
            continue
        text = _caption_text(caption)
        parts.insert(0, text)
        if not _is_subfigure(figure, text):
            break
    if any(parts):
        return " ".join(p for p in parts if p)
    alt = str(media.get("alt") or "").strip()
    return alt or _PLACEHOLDER_CAPTION


# LaTeXML ids sub-figures "<figure id>.sfN"; their captions read "(a) ...".
_SUBFIGURE_ID = re.compile(r"\.sf\d+$")
_SUBCAPTION = re.compile(r"^\(?[a-z]\)\s")


def _is_subfigure(figure: Tag, caption: str) -> bool:
    return (
        "ltx_figure_panel" in (figure.get("class") or [])
        or bool(_SUBFIGURE_ID.search(str(figure.get("id") or "")))
        or bool(_SUBCAPTION.match(caption))
    )


def _caption_text(caption: Tag) -> str:
    return " ".join(extract_text_from_html(str(caption)).split())


class DocumentParseAuthError(RuntimeError):
    """The parse API rejected the configured key: a configuration error the
    run stops on, not a parse failure to fall back from (text only, no
    figures, with nothing said about why)."""


_PARSE_BACKOFF = tenacity.wait_exponential_jitter(multiplier=2, max=20)


def _parse_retry_wait(state: tenacity.RetryCallState) -> float:
    """The API's Retry-After (capped at :data:`MAX_RETRY_AFTER_SECONDS`) when
    it sends one, else a jittered exponential wait."""
    error = state.outcome.exception() if state.outcome else None
    if isinstance(error, httpx.HTTPStatusError):
        seconds = parse_retry_after(error.response.headers.get("Retry-After"))
        if seconds is not None:
            return min(seconds, MAX_RETRY_AFTER_SECONDS)
    return _PARSE_BACKOFF(state)


def _transient_parse_error(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return is_retryable_status(exc.response.status_code)
    return isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError))


class PDFParser(RichParser):
    FIGURE_CATEGORIES = frozenset({"chart", "figure"})

    def __init__(
        self,
        figure_analysis_model_id: LanguageModelId,
        boto_session: boto3.Session,
        timeout: int = DEFAULT_TIMEOUT,
        api_key: str | None = None,
        callbacks: list[Any] | None = None,
        *,
        figure_analyser: Runnable | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        super().__init__(
            figure_analysis_model_id,
            boto_session,
            timeout,
            callbacks,
            figure_analyser=figure_analyser,
            http_client=http_client,
        )
        self.api_key = api_key or os.environ.get(EnvVars.UPSTAGE_API_KEY.value)
        if not self.api_key:
            raise ValueError(
                f"{EnvVars.UPSTAGE_API_KEY.value} must be provided or set in environment"
            )

    async def parse(
        self,
        pdf_path: Path,
        figures_dir: Path | None = None,
        use_cache: bool = True,
        extract_text: bool = True,
    ) -> tuple[list[Figure], Content]:
        try:
            response = await self._get_or_parse_document(pdf_path, use_cache)
            elements = response.get("elements", [])

            figures_dir = figures_dir or pdf_path.parent / LocalPaths.FIGURES_DIR.value
            figures_dir.mkdir(parents=True, exist_ok=True)

            figures = await self._extract_figures(elements, pdf_path, figures_dir)
            content_html = _bind_figure_sources(
                escape_stray_angle_brackets(
                    response.get("content", {}).get("html", "").strip()
                ),
                figures,
            )
            text = extract_text_from_html(content_html)
            if len(text) < MIN_PARSED_TEXT_CHARS:
                raise ContentParseError(
                    f"Document parse returned only {len(text)} characters of text."
                )
            content = Content(text=text if extract_text else content_html)
            logger.info("Successfully extracted %d figures from PDF", len(figures))
            return figures, content
        except ParserError as e:
            logger.warning("Failed to parse PDF document '%s': %s", pdf_path, e)
            logger.info("Attempting fallback to PyMuPDF text extraction")
            return await self._parse_with_fallback(pdf_path, extract_text)

    async def _get_or_parse_document(
        self, pdf_path: Path, use_cache: bool
    ) -> dict[str, Any]:
        parsed_path = pdf_path.parent / LocalPaths.PARSED_FILE.value
        try:
            digest: str | None = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        except OSError:
            digest = None  # the parse request reports the unreadable file
        if use_cache and parsed_path.exists():
            cached = self._load_cached_response(parsed_path)
            # A newer arXiv version lands in the same folder: a cache made from
            # other bytes is stale. Caches written before the hash was stored
            # cannot be checked and are kept.
            stale = digest is not None and cached.get(_PDF_HASH_KEY, digest) != digest
            if _has_content(cached) and not stale:
                return cached
            logger.warning(
                "Ignoring %s cached parse at '%s'.",
                "stale" if stale else "empty",
                parsed_path,
            )

        response = await self._request_document_parse(pdf_path)
        # Never cache an empty response: it would pin the failure for re-runs.
        if _has_content(response):
            self._cache_response(
                parsed_path, {**response, _PDF_HASH_KEY: digest} if digest else response
            )
        return response

    @staticmethod
    def _cache_response(path: Path, response: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(response, f, indent=2, ensure_ascii=False)
        except OSError as e:
            logger.warning("Failed to cache response: %s", e)

    @staticmethod
    def _load_cached_response(path: Path) -> dict[str, Any]:
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ContentParseError(f"Failed to load cached response: {e}") from e

    @tenacity.retry(
        # A 429, a 5xx or a dropped connection is asked again, twice; a read
        # timeout is not (the parse may simply take longer, and every try is
        # billed): the text-only fallback follows.
        retry=tenacity.retry_if_exception(_transient_parse_error),
        stop=tenacity.stop_after_attempt(3),
        wait=_parse_retry_wait,
        reraise=True,
    )
    async def _post_document(self, name: str, data: bytes) -> dict[str, Any]:
        """The parse API's answer; a transient failure is asked again, so one
        blip does not cost the figures."""
        response = await self.async_client.post(
            AppConstants.External.UPSTAGE_DOCUMENT_PARSE.value,
            headers={"Authorization": f"Bearer {self.api_key}"},
            files={"document": (name, data, "application/pdf")},
        )
        response.raise_for_status()
        return response.json()

    async def _request_document_parse(self, pdf_path: Path) -> dict[str, Any]:
        try:
            data = pdf_path.read_bytes()
        except OSError as e:
            raise ContentParseError(f"Cannot read PDF file '{pdf_path}': {e}") from e
        try:
            return await self._post_document(pdf_path.name, data)
        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status in (401, 403):
                raise DocumentParseAuthError(
                    f"The document parse API rejected the key ({status}); "
                    f"check {EnvVars.UPSTAGE_API_KEY.value}."
                ) from e
            raise ContentParseError(f"Document parsing API request failed: {e}") from e
        except (httpx.HTTPError, OSError) as e:
            raise ContentParseError(f"Document parsing API request failed: {e}") from e
        except ValueError as e:
            # response.json() raises JSONDecodeError (a ValueError) on a non-JSON
            # / truncated API response — surface as a parse error, not a crash.
            raise ContentParseError(
                f"Document parsing API returned invalid JSON: {e}"
            ) from e

    async def _extract_figures(
        self, elements: list[dict[str, Any]], pdf_path: Path, figures_dir: Path
    ) -> list[Figure]:
        figure_data = []
        for index, element in enumerate(elements):
            category = element.get("category", "").lower()
            if category in self.FIGURE_CATEGORIES and element.get("coordinates"):
                figure_data.append(
                    {
                        "page": element["page"],
                        "coordinates": element["coordinates"],
                        "caption": _pdf_figure_caption(elements, index),
                        "figure_id": element.get("id", ""),
                    }
                )

        valid: list[dict[str, Any]] = []
        regions: list[Region] = []
        for fd in figure_data:
            try:
                regions.append(Region(**fd))
            except ValidationError as e:  # one bad box must not fail the parse
                logger.warning("Skipping figure with invalid coordinates: %s", e)
                continue
            valid.append(fd)
        figure_data = valid
        if not figure_data:
            return []

        paths = extract_figures_from_pdf(pdf_path, figures_dir, regions)

        # ``paths`` is aligned with ``regions`` (None where a crop failed), so a
        # skipped region can never shift captions onto the wrong image.
        tasks = [
            FigureReader.from_llm(
                figure_analyser=self.figure_analyser,
                figure_id=str(fd["figure_id"] or i),
                path=str(path),
                caption=fd["caption"] or None,
            )
            for i, (fd, path) in enumerate(zip(figure_data, paths, strict=True))
            if path is not None
        ]

        # Crop files are "<idx>.png", one per region: no duplicates to drop.
        return _completed_figures(await _bounded(tasks))

    async def _parse_with_fallback(
        self,
        pdf_path: Path,
        extract_text: bool = True,
    ) -> tuple[list[Figure], Content]:
        # Fallback when the primary (Upstage) parser fails, e.g. a 413 on a large
        # PDF. Use PyMuPDF: it reads the PDF's text layer directly, is
        # lightweight (no layout/OCR vision models, so it never OOMs the way
        # Unstructured "hi_res" did), and is already a dependency. For a
        # review/summary the text is what matters; figures are best-effort and
        # captured on the primary path when it succeeds, so the fallback is
        # text-only.
        try:
            text = await asyncio.to_thread(self._extract_text_with_fitz, pdf_path)
        except Exception as e:
            logger.error("PyMuPDF fallback parser failed: %s", e)
            raise ParserError(f"Both Upstage and PyMuPDF parsers failed: {e}") from e

        if not text.strip():
            raise ParserError(
                f"PyMuPDF extracted no text from '{pdf_path}' (the PDF may be "
                "scanned/image-only with no text layer)."
            )

        logger.info("PyMuPDF fallback parser extracted %d characters", len(text))
        return [], Content(text=text if extract_text else "", text_only=True)

    @staticmethod
    def _extract_text_with_fitz(pdf_path: Path) -> str:
        with pymupdf.open(str(pdf_path)) as doc:
            return "\n\n".join(page.get_text() for page in doc)


def extract_figures_from_pdf(
    pdf_path: Path,
    figures_dir: Path,
    regions: list[Region],
    zoom: int = 2,
    dpi: int = 300,
    figure_name_template: str = "{idx}.png",
) -> list[Path | None]:
    """Crop each region to an image; the result is aligned with ``regions``
    (``None`` for a region that could not be cropped)."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    figures_dir.mkdir(parents=True, exist_ok=True)

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise RuntimeError(f"Failed to open PDF '{pdf_path}': {e}") from e

    with doc:
        return [
            _process_region(
                doc, region, idx, figures_dir, zoom, dpi, figure_name_template
            )
            for idx, region in enumerate(regions)
        ]


def _is_valid_region(region: Region, doc: pymupdf.Document) -> bool:
    page_index = region.page - 1
    return 0 <= page_index < len(doc)


def _process_region(
    doc: pymupdf.Document,
    region: Region,
    idx: int,
    figures_dir: Path,
    zoom: int,
    dpi: int,
    name_template: str,
) -> Path | None:
    if not _is_valid_region(region, doc):
        logger.warning(
            "Invalid page number %d for region %d. Skipping.", region.page, idx
        )
        return None

    try:
        page = doc[region.page - 1]
        coords = region.coordinates  # shape checked by Region
        rect_coords = [
            coords[0]["x"] * page.rect.width,
            coords[0]["y"] * page.rect.height,
            coords[2]["x"] * page.rect.width,
            coords[2]["y"] * page.rect.height,
        ]

        clip_rect = pymupdf.Rect(*rect_coords)
        mat = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip_rect, dpi=dpi)

        figure_path = figures_dir / name_template.format(idx=idx)
        pix.save(figure_path)
        return figure_path
    except Exception as e:
        logger.warning("Error processing region %d: %s", idx, e)
        return None


# Tags the document-parse API emits; any other "<" is the paper's own text
# (math such as y_{<t}, chat-template tokens like <start_of_turn>, "x <y").
# A tag is the name plus attribute pairs up to ">": "$0<p<1$" or "n<th" in the
# text are not tags even though "p" and "th" are tag names.
_UPSTAGE_TAG = re.compile(
    r"<(?!/?(?:p|br|h[1-6]|table|thead|tbody|tr|td|th|img|figure|figcaption|"
    r"caption|header|footer|ul|ol|li)"
    r"(?:\s+[\w-]+\s*=\s*(?:'[^']*'|\"[^\"]*\"|[^\s'\">]+))*\s*/?>)",
    re.IGNORECASE,
)


def escape_stray_angle_brackets(html: str) -> str:
    """Escape every ``<`` that does not open a document-parse tag, so the HTML
    parser keeps it as text instead of swallowing what follows."""
    return _UPSTAGE_TAG.sub("&lt;", html)


# A real caption: "Figure 3: …", "Fig. 3 …", "그림 3".
_CAPTION_START = re.compile(r"^\s*(?:fig(?:ure)?\.?|그림)\s*\d", re.IGNORECASE)
_CAPTION_LOOKAHEAD = 3


def _element_text(element: dict[str, Any]) -> str:
    html = element.get("content", {}).get("html", "")
    return " ".join(
        BeautifulSoup(escape_stray_angle_brackets(html), "html.parser")
        .get_text(" ")
        .split()
    )


def _pdf_figure_caption(elements: list[dict[str, Any]], index: int) -> str:
    """The "Figure N …" caption after a figure element (the figure's own
    ``alt`` is OCR text from inside the image), else "".

    Adjacent figure elements on the same page are the other panels of a
    multi-panel figure, so up to ``_CAPTION_LOOKAHEAD`` of them are skipped
    rather than ending the search; a figure on another page (or past that cap)
    ends it, so a logo or uncaptioned figure ahead of a figure run does not take
    the run's caption. Only the text elements count toward the lookahead.
    """
    page = elements[index].get("page")
    seen = panels = 0
    for element in elements[index + 1 :]:
        if element.get("category", "").lower() in PDFParser.FIGURE_CATEGORIES:
            panels += 1
            if element.get("page") != page or panels > _CAPTION_LOOKAHEAD:
                break
            continue
        text = _element_text(element)
        if _CAPTION_START.match(text):
            return text
        seen += 1
        if seen >= _CAPTION_LOOKAHEAD:
            break
    soup = BeautifulSoup(
        elements[index].get("content", {}).get("html", ""), "html.parser"
    )
    img = soup.find("img")
    alt = " ".join(str(img.get("alt") or "").split()) if isinstance(img, Tag) else ""
    return alt if _CAPTION_START.match(alt) else ""


def _has_content(response: dict[str, Any]) -> bool:
    html = response.get("content", {}).get("html", "")
    return bool(response.get("elements")) and bool(str(html).strip())


def _bind_figure_sources(html: str, figures: list[Figure]) -> str:
    """Point each document-parse ``<figure id=N>`` image at its cropped file.

    The parse output has no image sources; tying markers to figures by element
    id (not by order) keeps every caption on the image it describes.
    """
    if not html or not figures:
        return html
    by_id = {fig.figure_id: Path(fig.path).name for fig in figures}
    soup = BeautifulSoup(html, "html.parser")
    for figure_tag in soup.find_all("figure"):
        if not isinstance(figure_tag, Tag):
            continue
        name = by_id.get(str(figure_tag.get("id", "")))
        img = figure_tag.find("img")
        if name and isinstance(img, Tag):
            img["src"] = name
    return str(soup)


# As written by ``extract_text_from_html`` (whose alt never holds a double
# quote); the text is always extracted fresh, so no older form is read.
_IMAGE_MARKER = re.compile(r'\[Image:\s*alt="(?P<alt>[^"]*)",\s*src="(?P<src>[^"]*)"\]')


def _marker_text(value: str) -> str:
    """One line, no brackets or bare quotes: a figure marker must stay one
    parseable token through sentence splitting and section slicing."""
    flat = " ".join(value.split()).replace("[", "(").replace("]", ")")
    return flat.replace('"', "'")


_PLACEHOLDER_CAPTION = "Refer to caption"  # arXiv's alt/caption placeholder


def _real_text(value: str | None) -> str:
    text = (value or "").strip()
    return "" if text == _PLACEHOLDER_CAPTION else text


def _figure_description(figure: Figure) -> str:
    caption = _real_text(figure.caption)
    analysis = (figure.analysis or "").strip()
    if analysis:
        # Always labelled: checks tell a vision model's reading from the
        # paper's own words by it, caption or not.
        reading = f"(Figure analysis, approximate: {analysis})"
        return f"{caption} {reading}" if caption else reading
    return caption


def attach_figure_context(
    text: str, figures: list[Figure], *, is_pdf_parsed: bool
) -> str:
    """Rewrite ``[Image: ...]`` markers into figure references the writers can
    cite: the image path (file name for PDF-parsed papers, whose figures are
    published with the post) plus a description: the paper's own caption
    first, then the vision analysis labeled as approximate (writers must not
    take its readings as the paper's numbers). Markers matching no extracted
    figure are removed; no marker is ever paired with a figure by position."""
    by_name: dict[str, list[Figure]] = {}
    for fig in figures:
        by_name.setdefault(Path(fig.path).name, []).append(fig)

    def find(src: str) -> Figure | None:
        """The figure whose path is ``src`` or ends with it (HTML markers keep
        the page-relative src); the file name alone only when it is unique,
        so ``a/curve.png`` and ``b/curve.png`` never swap."""
        candidates = by_name.get(Path(src).name, [])
        relative = src.lstrip("./")
        exact = [
            f for f in candidates if f.path == src or f.path.endswith("/" + relative)
        ]
        if len(exact) == 1:
            return exact[0]
        return candidates[0] if len(candidates) == 1 else None

    sourceless = 0

    def repl(match: re.Match) -> str:
        nonlocal sourceless
        src_value = match.group("src").strip()
        alt_value = _real_text(" ".join(match.group("alt").split()))
        matched = find(src_value) if src_value else None
        if matched is None:
            if src_value:
                logger.warning("No extracted figure for image src '%s'", src_value)
            else:
                sourceless += 1
            return ""
        path = Path(matched.path).name if is_pdf_parsed else matched.path
        alt_text = _marker_text(alt_value or _real_text(matched.caption))
        description = _marker_text(_figure_description(matched) or alt_value)
        return f'[Image: alt="{alt_text}", src="{path}", caption="{description}"]'

    text = _IMAGE_MARKER.sub(repl, text)
    if sourceless:
        # e.g. a PDF parser that files a figure inside a table element: the
        # caption stays as text, the image itself is not available.
        logger.warning(
            "Dropped %d image(s) without a source (captions kept).", sourceless
        )
    return text
