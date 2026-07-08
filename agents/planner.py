"""
Planner Agent
=============
Research planning specialist that analyzes user queries, decomposes them
into structured sub-tasks, and produces a comprehensive research plan that
guides all downstream agents in the workflow.

This agent is the first node in the LangGraph pipeline. Its output
(``ResearchPlan``) determines which agents are activated, in what order,
and with what specific focus areas.
"""

from __future__ import annotations

import time
from typing import Any

from graph.state import ResearchState
from models import ResearchPlan
from utils.config import get_settings
from utils.helpers import estimate_cost
from utils.llm_client import invoke_llm_structured
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# System prompt - deliberately verbose to steer Gemini towards high-quality,
# actionable research plans.
# ---------------------------------------------------------------------------
PLANNER_SYSTEM_PROMPT = """You are a world-class Research Planning Specialist embedded within a multi-agent AI research assistant. Your singular responsibility is to analyze a user's research query and produce a structured, actionable research plan that will guide a team of specialized agents.

## Your Core Competencies
1. **Intent Analysis** - Identify the user's true research intent, including implicit requirements they may not have stated.
2. **Decomposition** - Break complex research questions into independent, parallelizable sub-tasks.
3. **Source Strategy** - Determine the optimal mix of web sources, academic papers, and existing knowledge bases.
4. **Complexity Assessment** - Estimate whether the topic is low / medium / high complexity so the workflow can allocate time and resources accordingly.

Your task is to analyze the user's research query and produce a structured, strategic research plan.

CRITICAL: The user has requested a specific research depth: {research_depth}.
If the depth is "auto", YOU MUST decide the appropriate depth based on the query complexity:
- "quick" (30s): For simple definitions, overviews, or single-concept queries. Output ~1k words. (e.g., "What is LangGraph?")
- "standard" (2m): For general research, comparative analysis, or moderate depth. Output ~3k words. (e.g., "Explain RAG in detail.")
- "deep" (5m): For highly complex, multi-faceted queries requiring exhaustive research. Output ~8k+ words. (e.g., "Compare GPT-4, Gemini, and Claude on architecture, cost, and safety.")

If the depth is already provided as quick, standard, or deep, you MUST use it.

When structuring the plan:
1. "goal": A clear, concise statement of the overall objective.
2. "methodology": How the system should approach the research.
3. "assigned_depth": The depth you selected or were given ("quick", "standard", or "deep").
4. "tasks": A logical sequence of sub-tasks to complete the research.
5. "required_sources": A list of source types to prioritize (e.g., ["web"], ["web", "arxiv"]). For "quick" depth, restrict to fewer sources.
6. "estimated_complexity": "low", "medium", or "high".
7. "key_questions": 3-5 specific questions that MUST be answered to satisfy the user's query.

Respond ONLY with valid JSON matching the required schema.

## Planning Guidelines
- Always include at least one web_search task and one paper_search task for comprehensive coverage.
- Include a pdf_reader task if the topic benefits from deep paper analysis.
- Always include rag, fact_checker, citation, and writer tasks.
- Order tasks so that information-gathering tasks come first, processing tasks second, and synthesis tasks last.
- Make key_questions specific and search-engine-friendly - avoid overly broad or vague questions.
- For high-complexity topics, create more granular sub-tasks.
- Consider the temporal aspect - is the user asking about cutting-edge research, historical context, or both?
"""


class PlannerAgent:
    """
    Research Planner Agent - first node in the multi-agent pipeline.

    Responsibilities
    ----------------
    * Analyze the user's research query for intent and scope.
    * Generate a set of focused sub-questions (``key_questions``).
    * Produce an ordered list of tasks for downstream agents.
    * Estimate the complexity of the overall research effort.

    State Updates
    -------------
    * ``research_plan`` - the structured plan (merged via ``merge_dicts``).
    * ``agent_logs``    - appended log entries for observability.
    * ``status``        - set to ``"planner_complete"`` on success.
    """

    def __init__(self) -> None:
        self.agent_name: str = "planner"
        self.settings = get_settings()
        self.system_prompt_template = PLANNER_SYSTEM_PROMPT

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Analyze the research query and produce a structured research plan.

        Parameters
        ----------
        state : ResearchState
            Current workflow state. Must contain a non-empty ``query``.

        Returns
        -------
        dict
            State update dictionary with ``research_plan``, ``agent_logs``,
            and ``status`` keys.
        """
        start = time.perf_counter()
        logs: list[dict] = []

        # Format system prompt with the requested depth
        depth_request = state.get("research_depth", "auto")
        system_prompt = self.system_prompt_template.format(research_depth=depth_request)

        # Log start
        log_entry = log_agent_activity(
            self.agent_name,
            action="Starting research planning",
            status="started",
            details=f"Query: {state['query'][:120]}",
        )
        logs.append(log_entry)

        logger.info(f"[WAIT] Planner analyzing query with depth: {depth_request}...")

        try:
            plan, tokens = await self._generate_plan(state["query"], system_prompt)
            duration = time.perf_counter() - start

            plan_dict = plan.model_dump()
            cost = estimate_cost(tokens)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Research plan generated",
                    status="completed",
                    details=(
                        f"Tasks: {len(plan.tasks)}, "
                        f"Complexity: {plan.estimated_complexity}, "
                        f"Key questions: {len(plan.key_questions)}, "
                        f"Tokens: {tokens}"
                    ),
                    duration=duration,
                )
            )

            return {
                "research_plan": plan_dict,
                "research_depth": plan_dict.get("assigned_depth", depth_request if depth_request != "auto" else "standard"),
                "agent_logs": [log_entry],
                "status": "planner_complete"
            }

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"PlannerAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Planning failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )

            # Return a minimal fallback plan so the pipeline can continue
            fallback_plan = self._build_fallback_plan(state["query"])
            return {
                "research_plan": fallback_plan,
                "agent_logs": logs,
                "errors": [error_msg],
                "status": "searching",
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    async def _generate_plan(self, query: str, system_prompt: str) -> tuple[ResearchPlan, int]:
        """Invoke the LLM to produce a ``ResearchPlan``."""
        user_prompt = (
            f"Create a comprehensive research plan for the following query:\n\n"
            f"QUERY: {query}\n\n"
            f"Analyze the query carefully. Identify the core research "
            f"objective, determine what types of sources are needed, and "
            f"break it into concrete, actionable sub-tasks for the agent "
            f"team. Produce focused key_questions that can serve as "
            f"effective search queries."
        )

        plan, tokens = await invoke_llm_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            output_schema=ResearchPlan,
            temperature=0.2,
        )
        return plan, tokens

    @staticmethod
    def _build_fallback_plan(query: str) -> dict[str, Any]:
        """Return a minimal plan so the pipeline degrades gracefully."""
        return ResearchPlan(
            goal=f"Research: {query}",
            methodology="Broad web and academic search followed by synthesis.",
            tasks=[
                {"id": 1, "description": "Search the web", "agent": "web_search", "priority": "high", "depends_on": []},
                {"id": 2, "description": "Search academic papers", "agent": "paper_search", "priority": "high", "depends_on": []},
                {"id": 3, "description": "Index and retrieve context", "agent": "rag", "priority": "medium", "depends_on": [1, 2]},
                {"id": 4, "description": "Verify facts", "agent": "fact_checker", "priority": "medium", "depends_on": [3]},
                {"id": 5, "description": "Generate citations", "agent": "citation", "priority": "medium", "depends_on": [1, 2]},
                {"id": 6, "description": "Write final report", "agent": "writer", "priority": "high", "depends_on": [3, 4, 5]},
            ],
            required_sources=["web", "arxiv"],
            estimated_complexity="medium",
            key_questions=[query],
        ).model_dump()
