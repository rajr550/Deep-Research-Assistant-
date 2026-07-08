"""
Research Paper Agent
====================
Searches academic repositories (primarily arXiv) for peer-reviewed and
pre-print research papers relevant to the user's query. The agent
generates multiple academic-style search queries, deduplicates results by
arXiv ID, and returns structured ``PaperResult`` records.

Runs in parallel with the ``WebSearchAgent`` during the search phase.
"""

from __future__ import annotations

import time
from typing import Any

from graph.state import ResearchState
from models import PaperResult
from tools.arxiv_tool import search_arxiv
from utils.config import get_settings
from utils.helpers import truncate_text
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)


class ResearchPaperAgent:
    """
    Research Paper Agent - discovers academic papers on arXiv.

    Responsibilities
    ----------------
    * Derive academic search queries from the research plan.
    * Call ``search_arxiv`` for each query.
    * Deduplicate papers by ``arxiv_id``.
    * Convert raw results into ``PaperResult`` model dicts.

    State Updates
    -------------
    * ``paper_results`` - list of paper dicts (appended via reducer).
    * ``agent_logs``    - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "paper_search"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Search arXiv for relevant academic papers.

        Parameters
        ----------
        state : ResearchState
            Must contain ``query`` and ideally ``research_plan``.

        Returns
        -------
        dict
            State update with ``paper_results`` and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []
        all_papers: list[dict] = []
        errors: list[str] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting academic paper search",
                status="started",
                details=f"Query: {state['query'][:120]}",
            )
        )

        try:
            queries = self._build_academic_queries(state)
            max_results_per_query = self.settings.MAX_PAPERS
            seen_ids: set[str] = set()

            logger.info(
                f"ResearchPaperAgent will execute {len(queries)} queries "
                f"(max {max_results_per_query} papers each)"
            )

            for idx, query in enumerate(queries, 1):
                try:
                    raw_papers = await search_arxiv(
                        query=query,
                        max_results=max_results_per_query,
                    )

                    new_count = 0
                    for raw in raw_papers:
                        arxiv_id = raw.get("arxiv_id", "")
                        if arxiv_id in seen_ids:
                            continue
                        seen_ids.add(arxiv_id)

                        paper = self._to_paper_result(raw)
                        all_papers.append(paper)
                        new_count += 1

                    logs.append(
                        log_agent_activity(
                            self.agent_name,
                            action=f"Query {idx}/{len(queries)} complete",
                            status="info",
                            details=(
                                f"Query: '{truncate_text(query, 80)}' -> "
                                f"{len(raw_papers)} found, {new_count} new"
                            ),
                        )
                    )

                except Exception as query_err:
                    error_msg = (
                        f"arXiv search failed for query "
                        f"'{truncate_text(query, 60)}': {query_err}"
                    )
                    logger.warning(error_msg)
                    errors.append(error_msg)
                    logs.append(
                        log_agent_activity(
                            self.agent_name,
                            action=f"Query {idx} failed",
                            status="error",
                            details=str(query_err),
                        )
                    )

            duration = time.perf_counter() - start
            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Academic paper search completed",
                    status="completed",
                    details=(
                        f"Total unique papers: {len(all_papers)} "
                        f"from {len(queries)} queries"
                    ),
                    duration=duration,
                )
            )

            result_dict: dict[str, Any] = {
                "paper_results": all_papers,
                "agent_logs": logs,
            }
            if errors:
                result_dict["errors"] = errors
            return result_dict

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"ResearchPaperAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Paper search failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )
            return {
                "paper_results": all_papers,
                "agent_logs": logs,
                "errors": [error_msg],
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    def _clean_query(self, query: str) -> str:
        """Clean and simplify a query string to make it arXiv search-friendly."""
        # Convert to lowercase
        q = query.lower()
        # Remove punctuation
        for char in ["?", "!", ".", ",", "(", ")", "[", "]", "{", "}", ":", ";", "\"", "'", "-", "_"]:
            q = q.replace(char, " ")
        # Remove common search stop words and conversational filler
        words = q.split()
        stop_words = {
            "a", "an", "the", "provide", "comprehensive", "overview", "of", 
            "including", "its", "and", "how", "does", "it", "work", "what", 
            "are", "is", "for", "with", "example", "pipeline", "in", "on", 
            "to", "by", "from", "at", "detailed", "study", "analysis", "paper"
        }
        filtered_words = [w for w in words if w not in stop_words and len(w) > 1]
        
        # If we filtered everything out, fall back to original words
        if not filtered_words:
            filtered_words = words
            
        # Return at most 5 keywords joined by spaces
        return " ".join(filtered_words[:5])

    def _build_academic_queries(self, state: ResearchState) -> list[str]:
        """
        Build academic-style search queries from the research plan.

        Uses key_questions from the planner and reformats them to be
        more effective for arXiv's search engine (which favours short,
        keyword-heavy queries).
        """
        queries: list[str] = []
        plan: dict = state.get("research_plan", {}) or {}

        # Use goal as a high-quality query if available
        goal = plan.get("goal", "")
        if goal:
            queries.append(self._clean_query(goal))

        # Key questions translated to shorter academic queries
        for question in plan.get("key_questions", []):
            cleaned = self._clean_query(question)
            if cleaned and cleaned not in queries:
                queries.append(cleaned)

        # Fallback to original query
        cleaned_orig = self._clean_query(state["query"])
        if cleaned_orig not in queries:
            queries.insert(0, cleaned_orig)

        # Cap queries to avoid rate limits
        return [q for q in queries if q][:4]

    @staticmethod
    def _to_paper_result(raw: dict) -> dict:
        """
        Convert a raw arXiv result dict into a ``PaperResult`` model dict.
        """
        paper = PaperResult(
            title=raw.get("title", "Untitled"),
            authors=raw.get("authors", []),
            abstract=raw.get("abstract", ""),
            year=raw.get("year", 0),
            pdf_url=raw.get("pdf_url"),
            arxiv_id=raw.get("arxiv_id", ""),
            categories=raw.get("categories", []),
            published_date=raw.get("published_date", ""),
            source="arxiv",
        )
        return paper.model_dump()
