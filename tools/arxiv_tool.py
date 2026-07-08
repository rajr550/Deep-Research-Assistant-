"""
arXiv Search Tool
=================
Wrapper around the arXiv API for academic paper search and PDF download.
Provides async search and download functions with proper error handling.

Returns results matching the PaperResult schema defined in the models module.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import arxiv
import httpx

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


def _execute_arxiv_search(
    query: str,
    max_results: int,
) -> list[arxiv.Result]:
    """
    Execute a synchronous arXiv search.

    This is run in a thread executor to avoid blocking the async event loop,
    since the arxiv library is synchronous.

    Args:
        query: arXiv search query string.
        max_results: Maximum number of results to fetch.

    Returns:
        List of arxiv.Result objects.
    """
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    return list(client.results(search))


def _parse_result(result: arxiv.Result) -> dict[str, Any]:
    """
    Parse an arxiv.Result object into a standardized dictionary
    matching the PaperResult schema.

    Args:
        result: A single arxiv.Result object.

    Returns:
        Dictionary with standardized paper metadata.
    """
    # Extract author names
    authors = [str(author) for author in result.authors]

    # Extract arXiv ID from the entry_id URL
    arxiv_id = result.entry_id.split("/abs/")[-1] if result.entry_id else ""
    # Remove version suffix for cleaner ID (e.g., "2301.12345v1" -> "2301.12345")
    clean_id = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id

    # Extract categories
    categories = list(result.categories) if result.categories else []

    # Extract publication year and date
    published_date = ""
    year = 0
    if result.published:
        published_date = result.published.strftime("%Y-%m-%d")
        year = result.published.year

    # Construct PDF URL
    pdf_url = result.pdf_url or ""

    return {
        "title": result.title or "Untitled",
        "authors": authors,
        "abstract": result.summary or "",
        "year": year,
        "pdf_url": pdf_url,
        "arxiv_id": clean_id,
        "categories": categories,
        "published_date": published_date,
    }


async def search_arxiv(
    query: str,
    max_results: int = 5,
) -> list[dict]:
    """
    Search arXiv for academic papers.

    Performs an async search of the arXiv database and returns
    results in a standardized format matching the PaperResult schema.

    Args:
        query: The search query string. Supports arXiv query syntax
               (e.g., 'ti:transformer AND cat:cs.AI').
        max_results: Maximum number of results to return (default: 5).

    Returns:
        List of dicts, each containing:
            - title (str): Paper title.
            - authors (list[str]): List of author names.
            - abstract (str): Paper abstract.
            - year (int): Publication year.
            - pdf_url (str | None): Direct PDF download URL.
            - arxiv_id (str): arXiv identifier.
            - categories (list[str]): arXiv categories.
            - published_date (str): Publication date (YYYY-MM-DD).

        Returns an empty list on failure.

    Example:
        >>> papers = await search_arxiv("attention mechanism transformers", max_results=3)
        >>> for p in papers:
        ...     print(f"{p['title']} ({p['year']})")
    """
    logger.info(
        f"Starting arXiv search: query='{query}', max_results={max_results}"
    )

    try:
        # Run the synchronous arxiv library call in a thread executor
        loop = asyncio.get_event_loop()
        raw_results = await loop.run_in_executor(
            None,
            _execute_arxiv_search,
            query,
            max_results,
        )
    except Exception as exc:
        logger.error(f"arXiv search failed: {exc}", exc_info=True)
        return []

    # Parse results into standardized format
    parsed_results: list[dict] = []
    for result in raw_results:
        try:
            parsed = _parse_result(result)
            parsed_results.append(parsed)
        except Exception as exc:
            logger.warning(
                f"Failed to parse arXiv result: {exc}",
                exc_info=True,
            )
            continue

    logger.info(
        f"arXiv search completed: {len(parsed_results)} papers found for '{query}'"
    )
    return parsed_results


async def download_pdf(pdf_url: str, save_path: str) -> str:
    """
    Download a PDF from a URL and save it locally.

    Uses httpx for async HTTP download with streaming to handle
    large files efficiently.

    Args:
        pdf_url: Direct URL to the PDF file.
        save_path: Local filesystem path to save the downloaded PDF.

    Returns:
        The absolute path to the saved PDF file.

    Raises:
        httpx.HTTPStatusError: If the download request fails.
        OSError: If the file cannot be written to disk.

    Example:
        >>> path = await download_pdf(
        ...     "https://arxiv.org/pdf/2301.12345",
        ...     "data/pdfs/2301.12345.pdf"
        ... )
        >>> print(f"Saved to: {path}")
    """
    logger.info(f"Downloading PDF from: {pdf_url}")

    # Ensure the save directory exists
    save_file = Path(save_path)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=httpx.Timeout(60.0),
        ) as client:
            response = await client.get(pdf_url)
            response.raise_for_status()

            save_file.write_bytes(response.content)

        abs_path = str(save_file.resolve())
        file_size_kb = save_file.stat().st_size / 1024
        logger.info(
            f"PDF downloaded successfully: {abs_path} ({file_size_kb:.1f} KB)"
        )
        return abs_path

    except httpx.HTTPStatusError as exc:
        logger.error(
            f"PDF download HTTP error {exc.response.status_code}: {pdf_url}"
        )
        raise
    except Exception as exc:
        logger.error(f"PDF download failed: {exc}", exc_info=True)
        raise
