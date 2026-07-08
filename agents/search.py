"""
Web Search Agent
================
Performs targeted web searches using the Tavily API to gather current,
high-quality information from the open web. The agent generates multiple
search queries derived from the research plan's key questions and
aggregates the results with deduplication.

The agent runs in parallel with the ``ResearchPaperAgent`` during the
search phase of the pipeline.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from graph.state import ResearchState
from models import WebSearchResult
from tools.tavily_tool import tavily_search
from utils.config import get_settings
from utils.helpers import clean_text, truncate_text
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)


class WebSearchAgent:
    """
    Web Search Agent - gathers information from the open web.

    Responsibilities
    ----------------
    * Derive effective search queries from the research plan.
    * Execute multiple Tavily searches with error recovery.
    * Deduplicate results by URL.
    * Convert raw results into ``WebSearchResult`` model dicts.

    State Updates
    -------------
    * ``web_results`` - list of web search result dicts (appended).
    * ``agent_logs``  - log entries for observability.
    """

    def __init__(self) -> None:
        self.agent_name: str = "web_search"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Execute web searches based on the research plan.

        Parameters
        ----------
        state : ResearchState
            Must contain ``query`` and ideally ``research_plan`` with
            ``key_questions``.

        Returns
        -------
        dict
            State update with ``web_results`` and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []
        all_results: list[dict] = []
        errors: list[str] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting web search",
                status="started",
                details=f"Query: {state['query'][:120]}",
            )
        )

        try:
            queries = self._build_search_queries(state)
            logger.info(f"WebSearchAgent will execute {len(queries)} queries")

            seen_urls: set[str] = set()

            for idx, query in enumerate(queries, 1):
                try:
                    results = await self._execute_search(query)

                    for raw in results:
                        url = raw.get("url", "")
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)

                        result = self._to_web_search_result(raw, query)
                        all_results.append(result)

                    logs.append(
                        log_agent_activity(
                            self.agent_name,
                            action=f"Search query {idx}/{len(queries)} complete",
                            status="info",
                            details=f"Query: '{truncate_text(query, 80)}' -> {len(results)} results",
                        )
                    )

                except Exception as search_err:
                    error_msg = f"Search failed for query '{query[:60]}': {search_err}"
                    logger.warning(error_msg)
                    errors.append(error_msg)
                    logs.append(
                        log_agent_activity(
                            self.agent_name,
                            action=f"Search query {idx} failed",
                            status="error",
                            details=str(search_err),
                        )
                    )

            duration = time.perf_counter() - start
            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Web search completed",
                    status="completed",
                    details=f"Total unique results: {len(all_results)} from {len(queries)} queries",
                    duration=duration,
                )
            )

            result_dict: dict[str, Any] = {
                "web_results": all_results,
                "agent_logs": logs,
            }
            if errors:
                result_dict["errors"] = errors
            return result_dict

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"WebSearchAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Web search failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )
            return {
                "web_results": all_results,
                "agent_logs": logs,
                "errors": [error_msg],
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    def _build_search_queries(self, state: ResearchState) -> list[str]:
        """
        Derive a set of search queries from the research plan.

        Falls back to the raw user query if no plan is available.
        """
        queries: list[str] = []
        plan: dict = state.get("research_plan", {}) or {}

        # Key questions from the planner are search-ready
        key_questions: list[str] = plan.get("key_questions", [])
        if key_questions:
            queries.extend(key_questions)

        # Always include the original query as a baseline
        if state["query"] not in queries:
            queries.insert(0, state["query"])

        # Cap to avoid excessive API calls
        max_queries = min(len(queries), 5)
        return queries[:max_queries]

    async def _execute_search(self, query: str) -> list[dict]:
        """
        Call the Tavily search tool with retry tolerance.

        Returns the raw list of result dicts from the Tavily client.
        """
        results = await tavily_search(query)
        return results if results else []

    def _to_web_search_result(self, raw: dict, query_used: str) -> dict:
        """
        Convert a raw Tavily result dict into a ``WebSearchResult``
        model dict suitable for state storage.
        """
        result = WebSearchResult(
            title=raw.get("title", "Untitled"),
            url=raw.get("url", ""),
            summary=clean_text(raw.get("content", raw.get("summary", ""))),
            raw_content=raw.get("raw_content", ""),
            confidence=self._estimate_relevance(raw, query_used),
            source_type=self._classify_source(raw.get("url", "")),
            retrieved_at=datetime.now().isoformat(),
        )
        return result.model_dump()

    @staticmethod
    def _estimate_relevance(result: dict, query: str) -> float:
        """
        Heuristic relevance score based on keyword overlap between
        the query and the result content.
        """
        query_terms = set(query.lower().split())
        content = (
            result.get("title", "") + " " + result.get("content", "")
        ).lower()

        if not query_terms:
            return 0.5

        matches = sum(1 for term in query_terms if term in content)
        score = min(matches / max(len(query_terms), 1), 1.0)
        # Scale to 0.3 - 1.0 range (baseline relevance for returned results)
        return round(0.3 + score * 0.7, 2)

    @staticmethod
    def _classify_source(url: str) -> str:
        """Classify a URL into a broad source category."""
        url_lower = url.lower()
        if any(d in url_lower for d in [".edu", "scholar.google", "researchgate"]):
            return "academic"
        if any(d in url_lower for d in [".gov", "nih.gov", "europa.eu"]):
            return "government"
        if any(d in url_lower for d in ["arxiv.org", "doi.org", "springer", "ieee"]):
            return "journal"
        if any(d in url_lower for d in ["github.com", "gitlab.com"]):
            return "code_repository"
        if any(d in url_lower for d in ["wikipedia.org"]):
            return "encyclopedia"
        return "web"
