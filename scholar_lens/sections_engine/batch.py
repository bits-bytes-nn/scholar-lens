import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from scholar_lens.adapters.retry import (
    RetryableBase,
    is_transient_error,
    stops_the_run,
)

logger = logging.getLogger(__name__)


class BatchProcessor(BaseModel):
    """Runs a LangChain chain over many items in chunks.

    Each chunk goes through ``abatch(..., return_exceptions=True)``; only the
    items that failed transiently (throttling, timeouts) are retried one by one
    with the shared retry policy, so successful results are never re-billed and
    a deterministic failure (truncated output, invalid input) is not paid for
    twice. Results stay aligned with the inputs: an item that still fails
    yields ``None``.
    """

    max_concurrency: int = Field(default=5, ge=1)
    batch_size: int = Field(default=10, ge=1)
    # INFO progress line every N chunks (long runs otherwise look stuck).
    progress_every: int = Field(default=5, ge=1)

    async def aexecute_with_fallback(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        batch_func: Callable[..., Awaitable[list[Any]]],
        sequential_func: Callable[[dict[str, Any]], Awaitable[Any]],
        task_name: str,
    ) -> list[Any]:
        if not items_to_process:
            return []
        retrying = RetryableBase._retry(task_name)(sequential_func)
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def retry_one(single_input: dict[str, Any]) -> Any:
            async with semaphore:
                try:
                    return await retrying(single_input)
                except Exception as e:
                    if stops_the_run(e):
                        raise
                    logger.error("'%s' failed for one item: %s", task_name, e)
                    return None

        results: list[Any] = []
        total_chunks = -(-len(items_to_process) // self.batch_size)
        for number, start in enumerate(
            range(0, len(items_to_process), self.batch_size), start=1
        ):
            chunk = items_to_process[start : start + self.batch_size]
            chunk_inputs = prepare_inputs_func(chunk)
            if not chunk_inputs:
                logger.warning(
                    "No valid inputs for '%s' chunk at %d; skipping.", task_name, start
                )
                # One result per item, always: a skipped chunk is None each,
                # so the later items keep their positions.
                results.extend([None] * len(chunk))
                continue
            if len(chunk_inputs) != len(chunk):
                raise ValueError(
                    f"'{task_name}': {len(chunk_inputs)} inputs for "
                    f"{len(chunk)} items (one per item, or none for the chunk)."
                )
            chunk_results = list(
                await batch_func(
                    chunk_inputs,
                    config=RunnableConfig(max_concurrency=self.max_concurrency),
                    return_exceptions=True,
                )
            )
            errors = {
                i: r for i, r in enumerate(chunk_results) if isinstance(r, Exception)
            }
            failed = [i for i, e in errors.items() if is_transient_error(e)]
            for error in errors.values():
                if stops_the_run(error):
                    raise error
            for i, error in errors.items():
                if i not in failed:
                    logger.error("'%s' failed for one item: %s", task_name, error)
                    chunk_results[i] = None
            if failed:
                logger.warning(
                    "'%s': retrying %d of %d items individually.",
                    task_name,
                    len(failed),
                    len(chunk_inputs),
                )
                retried = await asyncio.gather(
                    *(retry_one(chunk_inputs[i]) for i in failed)
                )
                for i, value in zip(failed, retried, strict=True):
                    chunk_results[i] = value
            results.extend(chunk_results)
            if number % self.progress_every == 0 and number < total_chunks:
                logger.info(
                    "'%s': %d/%d items done.",
                    task_name,
                    len(results),
                    len(items_to_process),
                )
        logger.info("Completed '%s': %d results", task_name, len(results))
        return results
