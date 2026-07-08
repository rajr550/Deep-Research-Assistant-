"""
Report Writer Agent
===================
The culminating agent in the research pipeline. Synthesises all gathered
context - research plan, web results, academic papers, PDF extractions,
RAG context, fact verification, and citations - into a comprehensive,
well-structured, and beautifully formatted Markdown research report.

This is the most important agent: the quality of its output is the
single most visible deliverable of the entire multi-agent system.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from graph.state import ResearchState
from models import ReportSection, ResearchReport
from utils.config import get_settings
from utils.helpers import truncate_text
from utils.llm_client import invoke_llm
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

WRITER_SYSTEM_PROMPT = """You are an elite Research Report Writer producing publication-quality research reports for a multi-agent AI research assistant. Your reports must be comprehensive, well-structured, analytically rigorous, and beautifully formatted in Markdown.

## Report Structure (MANDATORY sections in this order)

1. **Executive Summary** - A concise 150-250 word overview of the research findings, key takeaways, and confidence level. This should be self-contained for readers who only read this section.

2. **Introduction** - Set the context. Explain why this research question matters and directly address the core of the user's query.

3. **Methodology** - Describe how the research was conducted.

4. **Research Findings** - The core of the report. YOU MUST DIRECTLY ANSWER EVERY PART OF THE USER'S QUERY. If the user asked for code examples, tutorials, specific formats, or comparisons, they MUST be included here in extreme detail. Use:
   - Clear sub-headings for each major finding area
   - Inline citations using [1], [2], etc. format matching the References section
   - Code blocks (if applicable to the query)
   - Direct quotes when particularly relevant

5. **Comparison Table** - A markdown table comparing key aspects, technologies, approaches, or perspectives discovered during research. Every report should have at least one comparison table.

6. **Advantages** - Key benefits, strengths, or positive aspects discovered about the research topic.

7. **Disadvantages** - Limitations, risks, challenges, or negative aspects discovered.

8. **Future Scope** - Forward-looking analysis:
   - Emerging trends
   - Open research questions
   - Predicted developments
   - Recommendations for further investigation

9. **References** - Complete list of all cited sources using [1], [2] numbering that matches inline citations. Use APA format when available.

## Writing Guidelines
- Write in a clear, professional, academic tone.
- Be analytical, not just descriptive - interpret and synthesize, don't just summarize.
- Use inline citations [1], [2], etc. throughout the report - every major claim should be cited.
- Include markdown formatting: headers (##, ###), bold, italic, bullet points, numbered lists, tables.
- Aim for 1500-3000 words in the main body (excluding references).
- The comparison table should have at least 3 columns and 3 rows.
- If fact verification found contradictions, acknowledge them transparently.
- If confidence is low in certain areas, state that explicitly.
- **Code & Implementation**: When the query requests code examples or implementation instructions, use your own complete, pre-trained programming knowledge to write actual, functional, syntactically correct code (e.g. LangChain LCEL, HuggingFace, etc.), rather than copy-pasting or relying only on placeholder code snippet templates that may be present in the retrieved context.

## Output Format
Return the full report as a single Markdown document. Do NOT wrap it in JSON or code fences.
Start directly with the report title using a single # heading.
"""


class ReportWriterAgent:
    """
    Report Writer Agent - produces the final research report.

    This is the most important agent in the pipeline. It synthesises
    all available context into a publication-quality Markdown report.

    Responsibilities
    ----------------
    * Consume all upstream state: plan, web results, papers, PDFs,
      RAG context, fact verification, and citations.
    * Produce a structured report with mandatory sections.
    * Incorporate inline citations using ``[1]``, ``[2]`` format.
    * Generate both the full report and per-section metadata.

    State Updates
    -------------
    * ``report``          - the full Markdown report string.
    * ``report_sections`` - list of section dicts for programmatic access.
    * ``agent_logs``      - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "writer"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Generate the final research report from all available context.

        Parameters
        ----------
        state : ResearchState
            Should contain populated research data from upstream agents.

        Returns
        -------
        dict
            State update with ``report``, ``report_sections``,
            ``agent_logs``, and ``status``.
        """
        start = time.perf_counter()
        logs: list[dict] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting report generation",
                status="started",
                details=f"Query: {state['query'][:120]}",
            )
        )

        depth_instructions = ""
        research_depth = state.get("research_depth", "standard")
        if research_depth == "quick":
            depth_instructions = (
                "**RESEARCH DEPTH: QUICK**\n"
                "CRITICAL LENGTH CONSTRAINT: Output must be concise (~600-1000 words).\n"
                "MANDATORY SECTIONS: 1. Executive Summary, 2. Key Points (5-8 bullets), "
                "3. Definitions, 4. Current Trends, 5. References.\n"
                "Do NOT include Methodology, Comparison Table, Advantages, Disadvantages, or Future Scope unless specifically requested."
            )
        elif research_depth == "deep":
            depth_instructions = (
                "**RESEARCH DEPTH: DEEP**\n"
                "CRITICAL LENGTH CONSTRAINT: Output must be exhaustive, verbose, and highly detailed (~5000-10000 words). Expand on every point significantly.\n"
                "MANDATORY SECTIONS: 1. Executive Summary, 2. Research Objectives, "
                "3. Background, 4. Key Concepts, 5. Historical Timeline, "
                "6. Current State of Research, 7. Technical Deep Dive, 8. Major Research Papers, "
                "9. Comparison Table, 10. Industry Applications, 11. Case Studies, "
                "12. Advantages, 13. Limitations, 14. Open Problems, 15. Future Research, "
                "16. Conclusion, 17. References.\n"
                "WARNING: You must not be brief. Ensure massive depth and comprehensive detail in every single section."
            )
        else:
            depth_instructions = (
                "**RESEARCH DEPTH: STANDARD**\n"
                "CRITICAL LENGTH CONSTRAINT: Output must be balanced and detailed (~2000-4000 words). Do not skip details.\n"
                "MANDATORY SECTIONS: 1. Executive Summary, 2. Background, 3. Current State, "
                "4. Technical Details, 5. Advantages, 6. Limitations, 7. Comparison Table, "
                "8. Future Directions, 9. References."
            )

        try:
            context = self._build_context(state)
            report_text = await self._generate_report(state["query"], context, depth_instructions)
            duration = time.perf_counter() - start

            # Parse sections from the generated report
            sections = self._parse_sections(report_text)

            # Compute word count
            word_count = len(report_text.split())

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Report generation completed",
                    status="completed",
                    details=(
                        f"Sections: {len(sections)}, "
                        f"Word count: {word_count}, "
                        f"Characters: {len(report_text)}"
                    ),
                    duration=duration,
                )
            )

            return {
                "report": report_text,
                "report_sections": [s.model_dump() for s in sections],
                "agent_logs": logs,
                "status": "complete",
            }

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"ReportWriterAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Report generation failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )

            # Produce a minimal error report so the pipeline has output
            fallback_report = self._build_fallback_report(state, str(exc))
            return {
                "report": fallback_report,
                "report_sections": [],
                "agent_logs": logs,
                "errors": [error_msg],
                "status": "error",
            }

    # ------------------------------------------------------------------ #
    #  Context compilation
    # ------------------------------------------------------------------ #
    def _build_context(self, state: ResearchState) -> str:
        """
        Compile all available state into a structured context block
        for the LLM prompt.
        """
        sections: list[str] = []

        # ---- Research Plan ---- #
        plan = state.get("research_plan", {}) or {}
        if plan:
            sections.append(
                "## RESEARCH PLAN\n"
                f"Goal: {plan.get('goal', 'N/A')}\n"
                f"Methodology: {plan.get('methodology', 'N/A')}\n"
                f"Complexity: {plan.get('estimated_complexity', 'N/A')}\n"
                f"Key Questions: {json.dumps(plan.get('key_questions', []))}"
            )

        # ---- Web Results ---- #
        web_results = state.get("web_results", []) or []
        if web_results:
            web_lines = ["## WEB SOURCES"]
            for i, wr in enumerate(web_results, 1):
                web_lines.append(
                    f"[{i}] {wr.get('title', 'Untitled')}\n"
                    f"    URL: {wr.get('url', '')}\n"
                    f"    Content: {truncate_text(wr.get('summary', ''), 500)}"
                )
            sections.append("\n".join(web_lines))

        # ---- Paper Results ---- #
        papers = state.get("paper_results", []) or []
        if papers:
            paper_lines = ["## ACADEMIC PAPERS"]
            for i, pr in enumerate(papers, 1):
                ref_num = len(web_results) + i
                authors_str = ", ".join(pr.get("authors", [])[:4])
                paper_lines.append(
                    f"[{ref_num}] {pr.get('title', 'Untitled')}\n"
                    f"    Authors: {authors_str}\n"
                    f"    Year: {pr.get('year', 'N/A')}\n"
                    f"    Abstract: {truncate_text(pr.get('abstract', ''), 400)}"
                )
            sections.append("\n".join(paper_lines))

        # ---- PDF Extractions ---- #
        pdf_extractions = state.get("pdf_extractions", []) or []
        if pdf_extractions:
            pdf_lines = ["## PDF ANALYSIS"]
            for pdf in pdf_extractions:
                findings = pdf.get("key_findings", [])
                pdf_lines.append(
                    f"Paper: {pdf.get('paper_title', 'Unknown')}\n"
                    f"  Key Findings: {'; '.join(findings[:5])}\n"
                    f"  Methodology: {truncate_text(pdf.get('methodology', ''), 300)}\n"
                    f"  Conclusions: {truncate_text(pdf.get('conclusions', ''), 300)}"
                )
            sections.append("\n".join(pdf_lines))

        # ---- RAG Context ---- #
        rag_context = state.get("rag_context", []) or []
        if rag_context:
            rag_lines = ["## RETRIEVED CONTEXT (RAG)"]
            for i, ctx in enumerate(rag_context[:10], 1):
                rag_lines.append(f"Passage {i}: {truncate_text(ctx, 600)}")
            sections.append("\n".join(rag_lines))

        # ---- Fact Verification ---- #
        fact_v = state.get("fact_verification", {}) or {}
        if fact_v:
            sections.append(
                "## FACT VERIFICATION\n"
                f"Claims Checked: {fact_v.get('claims_checked', 0)}\n"
                f"Verified: {fact_v.get('verified_count', 0)}\n"
                f"Contradicted: {fact_v.get('contradicted_count', 0)}\n"
                f"Overall Confidence: {fact_v.get('overall_confidence', 'N/A')}\n"
                f"Agreements: {json.dumps(fact_v.get('agreements', []))}\n"
                f"Contradictions: {json.dumps(fact_v.get('contradictions', []))}"
            )

        # ---- Citations ---- #
        citations = state.get("citations", []) or []
        if citations:
            cite_lines = ["## AVAILABLE CITATIONS"]
            for cite in citations:
                cite_lines.append(
                    f"{cite.get('id', '')} {cite.get('apa_format', cite.get('title', ''))}"
                )
            sections.append("\n".join(cite_lines))

        return "\n\n".join(sections)

    # ------------------------------------------------------------------ #
    #  Report generation
    # ------------------------------------------------------------------ #
    async def _generate_report(self, query: str, context: str, depth_instructions: str) -> str:
        """Invoke the LLM to write the report."""
        user_prompt = (
            f"You are writing the final research report for the following query:\n\n"
            f"## Query\n{query}\n\n"
            f"**CRITICAL INSTRUCTION**: You must explicitly fulfill any specific requests made in the query above (e.g., if it asks for 'code', you MUST provide code snippets; if it asks for '3k words', you MUST maximize length to hit that target).\n\n"
            f"{depth_instructions}\n\n"
            f"## Available Context\n\n"
            f"{context}\n\n"
            f"Write the complete, formatted Markdown report now. Follow the exact section structure requested for the depth mode. "
            f"Incorporate inline citations [1], [2], etc. throughout."
        )

        response_text, tokens = await invoke_llm(
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
        )

        logger.info(f"Report generated: {len(response_text)} chars, ~{tokens} tokens")
        return response_text.strip()

    # ------------------------------------------------------------------ #
    #  Section parsing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse_sections(report: str) -> list[ReportSection]:
        """
        Parse the generated report into ``ReportSection`` objects by
        splitting on ``##`` headings.
        """
        sections: list[ReportSection] = []
        current_title = "Preamble"
        current_lines: list[str] = []
        order = 0

        for line in report.split("\n"):
            if line.startswith("## "):
                # Save previous section
                if current_lines:
                    content = "\n".join(current_lines).strip()
                    if content:
                        # Find inline citations used in this section
                        import re
                        citations_used = re.findall(r"\[\d+\]", content)
                        sections.append(
                            ReportSection(
                                title=current_title,
                                content=content,
                                citations_used=list(set(citations_used)),
                                order=order,
                            )
                        )
                        order += 1

                current_title = line.lstrip("#").strip()
                current_lines = []
            else:
                current_lines.append(line)

        # Save final section
        if current_lines:
            content = "\n".join(current_lines).strip()
            if content:
                import re
                citations_used = re.findall(r"\[\d+\]", content)
                sections.append(
                    ReportSection(
                        title=current_title,
                        content=content,
                        citations_used=list(set(citations_used)),
                        order=order,
                    )
                )

        return sections

    # ------------------------------------------------------------------ #
    #  Fallback
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_fallback_report(state: ResearchState, error: str) -> str:
        """Produce a minimal report when the LLM call fails."""
        query = state.get("query", "Unknown")
        web_count = len(state.get("web_results", []) or [])
        paper_count = len(state.get("paper_results", []) or [])

        return (
            f"# Research Report: {query}\n\n"
            f"## Executive Summary\n\n"
            f"This report was generated with limited processing due to an "
            f"error during report synthesis. {web_count} web sources and "
            f"{paper_count} academic papers were collected but could not "
            f"be fully synthesised.\n\n"
            f"## Error Details\n\n"
            f"The report writer encountered the following error: {error}\n\n"
            f"## Collected Sources\n\n"
            f"- Web sources: {web_count}\n"
            f"- Academic papers: {paper_count}\n\n"
            f"## References\n\n"
            f"*References could not be generated due to the error above.*\n"
        )
