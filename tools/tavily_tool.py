"""
Tavily Search Tool
==================
Wrapper around Tavily Search API for web search functionality.
Provides async search with retry logic, rate limiting, and
graceful error handling.

Uses the tavily-python library and returns results in a
standardized format matching the WebSearchResult schema.
"""

from __future__ import annotations

import asyncio
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tavily import TavilyClient

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def _create_client() -> TavilyClient:
    """
    Create and return a Tavily API client.

    Returns:
        Configured TavilyClient instance.

    Raises:
        ValueError: If TAVILY_API_KEY is not configured.
    """
    settings = get_settings()
    api_key = settings.TAVILY_API_KEY

    if not api_key or api_key.startswith("your-"):
        raise ValueError(
            "TAVILY_API_KEY is not configured. "
            "Set it in your .env file or environment variables. "
            "Get a key at https://tavily.com/"
        )

    return TavilyClient(api_key=api_key)


@retry(
    retry=retry_if_exception_type((ConnectionError, TimeoutError, OSError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=30),
    reraise=True,
)
def _search_with_retry(
    client: TavilyClient,
    query: str,
    max_results: int,
    search_depth: str,
) -> dict[str, Any]:
    """
    Execute a Tavily search with retry logic for transient errors.

    This synchronous helper is wrapped with tenacity retry to handle
    rate limits, connection errors, and timeouts gracefully.

    Args:
        client: Initialized TavilyClient.
        query: Search query string.
        max_results: Maximum number of results to return.
        search_depth: Search depth - 'basic' or 'advanced'.

    Returns:
        Raw search response dictionary from Tavily.
    """
    logger.debug(f"Executing Tavily search: query='{query}', depth={search_depth}")
    return client.search(
        query=query,
        max_results=max_results,
        search_depth=search_depth,
        include_raw_content=True,
    )


async def tavily_search(
    query: str,
    max_results: int = 10,
    search_depth: str = "advanced",
) -> list[dict]:
    """
    Search the web using Tavily API.

    Performs an async web search with retry logic for transient failures.
    Returns results in a standardized format matching the WebSearchResult
    schema defined in models.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (default: 10).
        search_depth: Search depth - 'basic' for fast or 'advanced' for
                      comprehensive results (default: 'advanced').

    Returns:
        List of dicts, each containing:
            - title (str): Page title.
            - url (str): Source URL.
            - summary (str): Content summary.
            - raw_content (str): Full extracted content.
            - confidence (float): Relevance confidence score (0.0-1.0).

        Returns an empty list on failure.

    Example:
        >>> results = await tavily_search("transformer architecture advances 2025")
        >>> for r in results:
        ...     print(f"{r['title']} ({r['confidence']:.2f})")
    """
    logger.info(
        f"Starting Tavily search: query='{query}', "
        f"max_results={max_results}, depth={search_depth}"
    )

    try:
        client = _create_client()
    except ValueError as exc:
        logger.error(f"Tavily client initialization failed: {exc}")
        return []

    try:
        # Run the synchronous Tavily client call in a thread executor
        # to avoid blocking the async event loop.
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            _search_with_retry,
            client,
            query,
            max_results,
            search_depth,
        )
    except Exception as exc:
        logger.error(f"Tavily search failed after retries: {exc}", exc_info=True)
        return []

    # Parse and normalize results
    raw_results = response.get("results", [])
    parsed_results: list[dict] = []

    for item in raw_results:
        parsed_results.append({
            "title": item.get("title", "Untitled"),
            "url": item.get("url", ""),
            "summary": item.get("content", ""),
            "raw_content": item.get("raw_content", "") or "",
            "confidence": float(item.get("score", 0.5)),
        })

    logger.info(
        f"Tavily search completed: {len(parsed_results)} results for '{query}'"
    )
    return parsed_results
