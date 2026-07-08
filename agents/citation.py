"""
Citation Agent
==============
Generates properly formatted APA citations from all sources collected
during the research workflow - web results, academic papers, and PDF
extractions. Uses the LLM to format citations correctly and detects
missing or incomplete citation data.

This agent enforces a strict policy of **never hallucinating references**
- only sources that actually exist in the state are cited.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from graph.state import ResearchState
from models import Citation, CitationReport
from utils.config import get_settings
from utils.helpers import truncate_text
from utils.llm_client import invoke_llm
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

CITATION_SYSTEM_PROMPT = """You are a Citation Formatting Specialist. Your task is to generate properly formatted APA-style citations from a list of source materials.

## Rules
1. ONLY cite sources that are explicitly provided in the input. NEVER invent or hallucinate references.
2. Each citation must include:
   - id: A reference ID like "[1]", "[2]", etc.
   - authors: List of author names (use "Unknown" if not available)
   - title: The title of the work
   - year: Publication year (use the current year if unknown for web sources)
   - source: Journal name, website name, or publisher
   - url: The URL if available
   - apa_format: The full APA-formatted citation string
   - citation_type: "paper" for academic papers, "web" for web sources
3. For web sources without author names, use the website name as the author.
4. For APA format, follow this pattern:
   - Paper: Author, A. B. (Year). Title of paper. *Journal Name*, Volume(Issue), Pages. URL
   - Web: Author. (Year, Month Day). Title of page. Website Name. URL
   - If information is missing, omit that part but keep the citation valid.
5. List any sources with insufficient data in the "missing_citations" field.

## Output Format
Respond with valid JSON matching this structure:
{
  "citations": [
    {
      "id": "[1]",
      "authors": ["Author Name"],
      "title": "Title of Work",
      "year": 2024,
      "source": "Source Name",
      "url": "https://...",
      "doi": null,
      "apa_format": "Formatted APA string",
      "citation_type": "web"
    }
  ],
  "missing_citations": ["Description of source with insufficient data"],
  "total_citations": <int>
}

Do NOT include markdown code fences. Return raw JSON only.
"""


class CitationAgent:
    """
    Citation Agent - generates APA-formatted citations from all sources.

    Responsibilities
    ----------------
    * Collect all sources from ``web_results`` and ``paper_results``.
    * Use the LLM to format proper APA citations.
    * Detect and report missing citation information.
    * Assign sequential reference IDs (``[1]``, ``[2]``, ).
    * **Never hallucinate** - only cite sources present in the state.

    State Updates
    -------------
    * ``citations``    - list of citation dicts (appended).
    * ``agent_logs``   - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "citation"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Generate APA citations from all collected sources.

        Parameters
        ----------
        state : ResearchState
            Should contain ``web_results`` and/or ``paper_results``.

        Returns
        -------
        dict
            State update with ``citations`` and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting citation generation",
                status="started",
            )
        )

        try:
            sources_text = self._compile_sources(state)

            if not sources_text.strip():
                duration = time.perf_counter() - start
                logs.append(
                    log_agent_activity(
                        self.agent_name,
                        action="No sources to cite",
                        status="completed",
                        details="No web_results or paper_results found",
                        duration=duration,
                    )
                )
                return {"citations": [], "agent_logs": logs}

            # Generate citations via LLM
            citation_report = await self._generate_citations(sources_text)
            duration = time.perf_counter() - start

            citations_list = citation_report.get("citations", [])
            missing = citation_report.get("missing_citations", [])

            # Convert to Citation model dicts for validation
            validated_citations: list[dict] = []
            for cite_data in citations_list:
                try:
                    citation = Citation(
                        id=cite_data.get("id", f"[{len(validated_citations)+1}]"),
                        authors=cite_data.get("authors", ["Unknown"]),
                        title=cite_data.get("title", "Untitled"),
                        year=cite_data.get("year", datetime.now().year),
                        source=cite_data.get("source", "Unknown"),
                        url=cite_data.get("url"),
                        doi=cite_data.get("doi"),
                        apa_format=cite_data.get("apa_format", ""),
                        citation_type=cite_data.get("citation_type", "web"),
                    )
                    validated_citations.append(citation.model_dump())
                except Exception as val_err:
                    logger.warning(f"Skipping invalid citation: {val_err}")
                    missing.append(f"Invalid citation data: {cite_data.get('title', 'unknown')}")

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Citation generation completed",
                    status="completed",
                    details=(
                        f"Generated {len(validated_citations)} citations, "
                        f"{len(missing)} missing/incomplete"
                    ),
                    duration=duration,
                )
            )

            return {
                "citations": validated_citations,
                "agent_logs": logs,
            }

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"CitationAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Citation generation failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )
            return {
                "citations": [],
                "agent_logs": logs,
                "errors": [error_msg],
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    def _compile_sources(self, state: ResearchState) -> str:
        """
        Build a structured text listing all sources for the LLM.
        """
        lines: list[str] = []
        source_num = 0

        # ---- Web results ---- #
        for wr in state.get("web_results", []) or []:
            source_num += 1
            lines.append(
                f"Source {source_num} [WEB]:\n"
                f"  Title: {wr.get('title', 'Untitled')}\n"
                f"  URL: {wr.get('url', '')}\n"
                f"  Summary: {truncate_text(wr.get('summary', ''), 200)}\n"
                f"  Retrieved: {wr.get('retrieved_at', '')}"
            )

        # ---- Paper results ---- #
        for pr in state.get("paper_results", []) or []:
            source_num += 1
            authors = ", ".join(pr.get("authors", []))
            lines.append(
                f"Source {source_num} [PAPER]:\n"
                f"  Title: {pr.get('title', 'Untitled')}\n"
                f"  Authors: {authors}\n"
                f"  Year: {pr.get('year', 'Unknown')}\n"
                f"  arXiv ID: {pr.get('arxiv_id', '')}\n"
                f"  PDF URL: {pr.get('pdf_url', '')}\n"
                f"  Categories: {', '.join(pr.get('categories', []))}\n"
                f"  Published: {pr.get('published_date', '')}"
            )

        if not lines:
            return ""

        return (
            f"Total sources to cite: {source_num}\n\n"
            + "\n\n".join(lines)
        )

    async def _generate_citations(self, sources_text: str) -> dict:
        """Invoke the LLM to produce formatted citations."""
        user_prompt = (
            f"Generate APA-formatted citations for ALL of the following "
            f"sources. Remember: ONLY cite these sources - do NOT invent "
            f"any additional references.\n\n"
            f"{sources_text}"
        )

        response_text, _tokens = await invoke_llm(
            system_prompt=CITATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )

        # Parse JSON
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(lines[1:])
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            import re
            json_match = re.search(r"\{[\s\S]*\}", cleaned)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            logger.warning("Could not parse citation response as JSON")
            return {"citations": [], "missing_citations": ["Failed to parse LLM response"], "total_citations": 0}
