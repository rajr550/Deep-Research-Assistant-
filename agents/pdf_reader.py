"""
PDF Analysis Agent
==================
Downloads academic paper PDFs, extracts their textual content using
PyMuPDF (``fitz``), and leverages the LLM to produce structured
summaries covering methodology, key findings, figures, tables,
equations, and conclusions.

PDFs are cached locally to avoid redundant downloads.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import httpx

from graph.state import ResearchState
from models import PDFExtraction
from utils.config import get_settings
from utils.helpers import truncate_text
from utils.llm_client import invoke_llm
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

# Maximum number of papers to download and analyse per run (guards latency).
_MAX_PAPERS_TO_PROCESS = 3

# Maximum characters of raw text to send to the LLM for summarisation.
_MAX_TEXT_FOR_LLM = 12_000

PDF_ANALYSIS_SYSTEM_PROMPT = """You are an expert academic paper analyst. Given the raw text extracted from a research paper PDF, produce a structured JSON analysis.

Your analysis MUST include:
1. **key_findings** - A list of 3-7 concise bullet points summarising the paper's main contributions and results.
2. **figures_described** - Descriptions of any figures referenced in the text (e.g., "Figure 1 shows the architecture of the proposed model").
3. **tables_described** - Descriptions of any tables referenced in the text.
4. **equations** - Important equations or formulas mentioned (use plain text representation).
5. **methodology** - A concise description (2-4 sentences) of the research methodology employed.
6. **conclusions** - A concise summary (2-4 sentences) of the paper's conclusions.

Respond ONLY with valid JSON matching this structure:
{
  "key_findings": ["..."],
  "figures_described": ["..."],
  "tables_described": ["..."],
  "equations": ["..."],
  "methodology": "...",
  "conclusions": "..."
}

If a field has no information, use an empty list [] or empty string "".
Do NOT include markdown code fences. Return raw JSON only.
"""


class PDFAnalysisAgent:
    """
    PDF Analysis Agent - extracts and summarises content from paper PDFs.

    Responsibilities
    ----------------
    * Download PDFs from ``paper_results[].pdf_url``.
    * Cache downloads in ``data/pdfs/`` to avoid redundant fetches.
    * Extract raw text page-by-page using PyMuPDF.
    * Use the LLM to structure extracted content into ``PDFExtraction``.

    State Updates
    -------------
    * ``pdf_extractions`` - list of extraction dicts (appended).
    * ``agent_logs``      - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "pdf_reader"
        self.settings = get_settings()
        self.cache_dir: Path = self.settings.PDF_CACHE_DIR

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Download, extract, and summarise PDFs from paper results.

        Parameters
        ----------
        state : ResearchState
            Must contain ``paper_results`` with ``pdf_url`` fields.

        Returns
        -------
        dict
            State update with ``pdf_extractions`` and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []
        extractions: list[dict] = []
        errors: list[str] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting PDF analysis",
                status="started",
            )
        )

        papers = state.get("paper_results", []) or []
        # Filter to papers that have a PDF URL
        papers_with_pdf = [p for p in papers if p.get("pdf_url")]
        papers_to_process = papers_with_pdf[:_MAX_PAPERS_TO_PROCESS]

        if not papers_to_process:
            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="No PDFs to process",
                    status="completed",
                    details="No paper_results with pdf_url found",
                    duration=time.perf_counter() - start,
                )
            )
            return {"pdf_extractions": [], "agent_logs": logs}

        logger.info(
            f"PDFAnalysisAgent will process {len(papers_to_process)} of "
            f"{len(papers_with_pdf)} available PDFs"
        )

        for idx, paper in enumerate(papers_to_process, 1):
            paper_title = paper.get("title", "Unknown")
            arxiv_id = paper.get("arxiv_id", f"unknown_{idx}")
            pdf_url = paper["pdf_url"]

            try:
                # 1. Download or use cached PDF
                pdf_path = await self._download_pdf(pdf_url, arxiv_id)

                # 2. Extract text with PyMuPDF
                raw_text, total_pages = self._extract_text(pdf_path)

                if not raw_text.strip():
                    logger.warning(f"No text extracted from {arxiv_id}")
                    errors.append(f"Empty text extraction for {paper_title}")
                    continue

                # 3. Use LLM to structure the content
                analysis = await self._analyse_with_llm(raw_text, paper_title)

                # 4. Build PDFExtraction
                extraction = PDFExtraction(
                    paper_title=paper_title,
                    arxiv_id=arxiv_id,
                    key_findings=analysis.get("key_findings", []),
                    figures_described=analysis.get("figures_described", []),
                    tables_described=analysis.get("tables_described", []),
                    equations=analysis.get("equations", []),
                    methodology=analysis.get("methodology", ""),
                    conclusions=analysis.get("conclusions", ""),
                    total_pages=total_pages,
                )
                extractions.append(extraction.model_dump())

                logs.append(
                    log_agent_activity(
                        self.agent_name,
                        action=f"PDF {idx}/{len(papers_to_process)} analysed",
                        status="info",
                        details=(
                            f"'{truncate_text(paper_title, 60)}' - "
                            f"{total_pages} pages, "
                            f"{len(analysis.get('key_findings', []))} findings"
                        ),
                    )
                )

            except Exception as paper_err:
                error_msg = (
                    f"PDF analysis failed for '{truncate_text(paper_title, 50)}': "
                    f"{paper_err}"
                )
                logger.warning(error_msg)
                errors.append(error_msg)
                logs.append(
                    log_agent_activity(
                        self.agent_name,
                        action=f"PDF {idx} failed",
                        status="error",
                        details=str(paper_err),
                    )
                )

        duration = time.perf_counter() - start
        logs.append(
            log_agent_activity(
                self.agent_name,
                action="PDF analysis completed",
                status="completed",
                details=f"Extracted {len(extractions)} of {len(papers_to_process)} papers",
                duration=duration,
            )
        )

        result: dict[str, Any] = {
            "pdf_extractions": extractions,
            "agent_logs": logs,
        }
        if errors:
            result["errors"] = errors
        return result

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    async def _download_pdf(self, url: str, arxiv_id: str) -> Path:
        """
        Download a PDF if not already cached; return the local path.
        """
        safe_name = arxiv_id.replace("/", "_").replace("\\", "_")
        pdf_path = self.cache_dir / f"{safe_name}.pdf"

        if pdf_path.exists() and pdf_path.stat().st_size > 0:
            logger.info(f"Using cached PDF: {pdf_path.name}")
            return pdf_path

        logger.info(f"Downloading PDF from {url}")
        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()

        pdf_path.write_bytes(response.content)
        logger.info(f"Saved PDF: {pdf_path.name} ({len(response.content)} bytes)")
        return pdf_path

    @staticmethod
    def _extract_text(pdf_path: Path) -> tuple[str, int]:
        """
        Extract text from a PDF file using PyMuPDF.

        Returns
        -------
        tuple[str, int]
            (full_text, total_pages)
        """
        doc = fitz.open(str(pdf_path))
        pages_text: list[str] = []
        total_pages = len(doc)

        for page_num in range(total_pages):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text)

        doc.close()
        full_text = "\n\n".join(pages_text)
        return full_text, total_pages

    async def _analyse_with_llm(self, raw_text: str, title: str) -> dict:
        """
        Use the LLM to produce a structured analysis of the paper text.
        """
        # Truncate to keep within context limits
        text_for_llm = truncate_text(raw_text, _MAX_TEXT_FOR_LLM)

        user_prompt = (
            f"Analyse the following text extracted from the paper titled "
            f"'{title}'.\n\n"
            f"--- EXTRACTED TEXT ---\n{text_for_llm}\n--- END ---\n\n"
            f"Produce the structured JSON analysis as instructed."
        )

        response_text, _tokens = await invoke_llm(
            system_prompt=PDF_ANALYSIS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )

        # Parse JSON from the response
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
                return json.loads(json_match.group())
            logger.warning("Could not parse LLM response as JSON, returning empty analysis")
            return {}
