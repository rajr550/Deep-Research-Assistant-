"""
Fact Verification Agent
=======================
Extracts key claims from all gathered research data and cross-references
them across web results, academic papers, and RAG context to detect
agreements, contradictions, and unsupported assertions. Assigns
confidence scores to the overall body of evidence.

This agent is critical for research integrity - it prevents the final
report from propagating unverified or contradictory claims.
"""

from __future__ import annotations

import json
import time
from typing import Any

from graph.state import ResearchState
from models import FactVerificationOutput
from utils.config import get_settings
from utils.helpers import truncate_text
from utils.llm_client import invoke_llm
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

FACT_CHECK_SYSTEM_PROMPT = """You are a meticulous Fact Verification Specialist working within a multi-agent research assistant. Your job is to audit the collected research data for accuracy, consistency, and evidential support.

## Your Responsibilities
1. **Claim Extraction** - Identify the 5-15 most important factual claims made across all provided sources.
2. **Cross-Reference** - For each claim, check whether it is:
   - **verified**: Supported by 2+ independent sources.
   - **contradicted**: Directly contradicted by at least one source.
   - **unsupported**: Only mentioned by a single source with no corroboration.
3. **Agreement Detection** - Identify key areas where multiple sources agree.
4. **Contradiction Detection** - Flag any conflicts between sources with specific details.
5. **Confidence Scoring** - Assign an overall confidence score (0.0-1.0) reflecting how trustworthy the collected evidence is as a whole.

## Output Format
Respond ONLY with valid JSON matching this exact structure:
{
  "claims_checked": <int>,
  "verified_count": <int>,
  "contradicted_count": <int>,
  "unsupported_count": <int>,
  "overall_confidence": <float 0.0-1.0>,
  "verifications": [
    {
      "claim": "<the claim text>",
      "status": "<verified|contradicted|unsupported>",
      "confidence": <float 0.0-1.0>,
      "supporting_sources": ["<source title or URL>"],
      "contradicting_sources": ["<source title or URL>"],
      "notes": "<optional explanation>"
    }
  ],
  "agreements": ["<area of agreement>"],
  "contradictions": ["<specific contradiction>"],
  "unsupported_claims": ["<claim lacking support>"]
}

Do NOT include markdown code fences. Return raw JSON only.
Be thorough, precise, and objective. Never fabricate sources or evidence.
"""


class FactVerificationAgent:
    """
    Fact Verification Agent - audits research data for accuracy.

    Responsibilities
    ----------------
    * Extract key claims from web results, paper abstracts, PDF
      extractions, and RAG context.
    * Cross-reference claims across multiple sources.
    * Detect agreements, contradictions, and unsupported assertions.
    * Assign per-claim and overall confidence scores.

    State Updates
    -------------
    * ``fact_verification`` - dict with full verification report (merged).
    * ``confidence_score``  - overall confidence float.
    * ``agent_logs``        - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "fact_checker"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Verify facts and assess confidence across all research data.

        Parameters
        ----------
        state : ResearchState
            Should contain populated ``web_results``, ``paper_results``,
            ``pdf_extractions``, and/or ``rag_context``.

        Returns
        -------
        dict
            State update with ``fact_verification``, ``confidence_score``,
            and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting fact verification",
                status="started",
            )
        )

        try:
            evidence_text = self._compile_evidence(state)

            if not evidence_text.strip():
                duration = time.perf_counter() - start
                logs.append(
                    log_agent_activity(
                        self.agent_name,
                        action="No evidence to verify",
                        status="completed",
                        details="No content found in state for verification",
                        duration=duration,
                    )
                )
                empty_result = FactVerificationOutput(
                    claims_checked=0,
                    verified_count=0,
                    contradicted_count=0,
                    unsupported_count=0,
                    overall_confidence=0.0,
                    verifications=[],
                ).model_dump()
                return {
                    "fact_verification": empty_result,
                    "confidence_score": 0.0,
                    "agent_logs": logs,
                }

            # Invoke the LLM for fact verification
            verification = await self._verify_facts(evidence_text, state["query"])
            duration = time.perf_counter() - start

            confidence = verification.get("overall_confidence", 0.5)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Fact verification completed",
                    status="completed",
                    details=(
                        f"Claims checked: {verification.get('claims_checked', 0)}, "
                        f"Verified: {verification.get('verified_count', 0)}, "
                        f"Contradicted: {verification.get('contradicted_count', 0)}, "
                        f"Unsupported: {verification.get('unsupported_count', 0)}, "
                        f"Confidence: {confidence:.2f}"
                    ),
                    duration=duration,
                )
            )

            return {
                "fact_verification": verification,
                "confidence_score": confidence,
                "agent_logs": logs,
            }

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"FactVerificationAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Fact verification failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )

            # Return a neutral result so the pipeline can continue
            fallback = FactVerificationOutput(
                claims_checked=0,
                verified_count=0,
                contradicted_count=0,
                unsupported_count=0,
                overall_confidence=0.5,
                verifications=[],
            ).model_dump()
            return {
                "fact_verification": fallback,
                "confidence_score": 0.5,
                "agent_logs": logs,
                "errors": [error_msg],
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    def _compile_evidence(self, state: ResearchState) -> str:
        """
        Compile all available evidence into a structured text block
        for the LLM to analyse.
        """
        sections: list[str] = []

        # ---- Web results ---- #
        web_results = state.get("web_results", []) or []
        if web_results:
            web_lines = ["## Web Sources"]
            for i, wr in enumerate(web_results, 1):
                title = wr.get("title", "Untitled")
                url = wr.get("url", "")
                summary = truncate_text(wr.get("summary", ""), 400)
                web_lines.append(
                    f"[Web-{i}] {title}\n  URL: {url}\n  Summary: {summary}"
                )
            sections.append("\n".join(web_lines))

        # ---- Paper results ---- #
        papers = state.get("paper_results", []) or []
        if papers:
            paper_lines = ["## Academic Papers"]
            for i, pr in enumerate(papers, 1):
                title = pr.get("title", "Untitled")
                authors = ", ".join(pr.get("authors", [])[:3])
                abstract = truncate_text(pr.get("abstract", ""), 400)
                paper_lines.append(
                    f"[Paper-{i}] {title}\n  Authors: {authors}\n  Abstract: {abstract}"
                )
            sections.append("\n".join(paper_lines))

        # ---- PDF extractions ---- #
        pdf_extractions = state.get("pdf_extractions", []) or []
        if pdf_extractions:
            pdf_lines = ["## PDF Analysis"]
            for i, pdf in enumerate(pdf_extractions, 1):
                title = pdf.get("paper_title", "Unknown")
                findings = pdf.get("key_findings", [])
                findings_str = "; ".join(findings[:5]) if findings else "N/A"
                conclusions = truncate_text(pdf.get("conclusions", ""), 300)
                pdf_lines.append(
                    f"[PDF-{i}] {title}\n  Findings: {findings_str}\n  Conclusions: {conclusions}"
                )
            sections.append("\n".join(pdf_lines))

        # ---- RAG context ---- #
        rag_context = state.get("rag_context", []) or []
        if rag_context:
            rag_lines = ["## Retrieved Context (RAG)"]
            for i, ctx in enumerate(rag_context[:8], 1):
                rag_lines.append(f"[RAG-{i}] {truncate_text(ctx, 500)}")
            sections.append("\n".join(rag_lines))

        return "\n\n".join(sections)

    async def _verify_facts(self, evidence: str, query: str) -> dict:
        """Invoke the LLM with the compiled evidence for fact checking."""
        user_prompt = (
            f"Research Query: {query}\n\n"
            f"Below is all the evidence collected from multiple sources. "
            f"Extract the key claims, cross-reference them, and produce "
            f"your fact verification report.\n\n"
            f"{evidence}"
        )

        response_text, _tokens = await invoke_llm(
            system_prompt=FACT_CHECK_SYSTEM_PROMPT,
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
            result = json.loads(cleaned)
            # Validate via Pydantic
            validated = FactVerificationOutput.model_validate(result)
            return validated.model_dump()
        except (json.JSONDecodeError, Exception) as e:
            import re
            json_match = re.search(r"\{[\s\S]*\}", cleaned)
            if json_match:
                try:
                    result = json.loads(json_match.group())
                    validated = FactVerificationOutput.model_validate(result)
                    return validated.model_dump()
                except Exception:
                    pass
            logger.warning(f"Could not parse fact verification response: {e}")
            return FactVerificationOutput(
                claims_checked=0,
                verified_count=0,
                contradicted_count=0,
                unsupported_count=0,
                overall_confidence=0.5,
                verifications=[],
            ).model_dump()
