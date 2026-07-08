"""
LangGraph Research Workflow
============================
Core orchestration engine for the multi-agent research assistant.

Uses the **Supervisor pattern**: a central supervisor LLM node inspects
the current state and decides which specialist agent to invoke next.
The graph supports parallel search execution, reflection loops when
confidence is below threshold, and streaming state updates.

Graph Topology
--------------
    START  supervisor
    supervisor  (conditional routing):
         planner        supervisor
         parallel_search  supervisor
         pdf_reader     supervisor
         rag            supervisor
         fact_checker   supervisor
         citation       supervisor
         writer         supervisor
         reviewer       supervisor
         FINISH         END
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from datetime import datetime
from typing import Any, AsyncGenerator, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.planner import PlannerAgent
from agents.search import WebSearchAgent
from agents.paper import ResearchPaperAgent
from agents.pdf_reader import PDFAnalysisAgent
from agents.rag import RAGAgent
from agents.fact_checker import FactVerificationAgent
from agents.citation import CitationAgent
from agents.writer import ReportWriterAgent

from graph.state import ResearchState, create_initial_state
from utils.config import get_settings
from utils.helpers import generate_session_id, format_duration, estimate_cost
from utils.llm_client import invoke_llm
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)


# 
# SUPERVISOR SYSTEM PROMPT
# 

SUPERVISOR_SYSTEM_PROMPT = """You are the **Supervisor Agent** of a multi-agent research assistant system.

Your role is to analyze the current research state and decide which agent to invoke next.
You must return your decision as a JSON object with exactly one key: "next_agent".

## Available Agents

| Agent Key          | Agent Name               | Purpose                                                         |
|--------------------|--------------------------|----------------------------------------------------------------|
| `planner`          | Planner Agent            | Creates a structured research plan with sub-tasks and strategy |
| `parallel_search`  | Parallel Search          | Runs web search AND paper search concurrently                  |
| `pdf_reader`       | PDF Analysis Agent       | Extracts detailed content from research paper PDFs             |
| `rag`              | RAG Agent                | Indexes collected documents and retrieves relevant context     |
| `fact_checker`     | Fact Verification Agent  | Cross-references claims against collected evidence             |
| `citation`         | Citation Agent           | Generates properly formatted citations for all sources         |
| `writer`           | Report Writer Agent      | Composes the final research report with citations              |
| `reviewer`         | Reviewer Agent           | Evaluates report quality and decides if more work is needed    |
| `FINISH`           | End Workflow             | Signals that the research is complete                          |

## Standard Research Workflow

The typical flow is:
1. **planner** -> Create a structured research plan
2. **parallel_search** -> Gather web results and academic papers simultaneously
3. **pdf_reader** -> Extract content from discovered papers (if PDFs are available)
4. **rag** -> Index all collected documents and build retrieval context
5. **fact_checker** -> Verify key claims using the evidence base
6. **citation** -> Generate formatted citations for all sources used
7. **writer** -> Compose the research report using all gathered material
8. **reviewer** -> Evaluate the report; may loop back for improvements
9. **FINISH** -> End when the report meets quality standards

## Decision Rules

Apply these rules in order:

1. **If no research plan exists** (`research_plan` is empty) -> `planner`
2. **If no search results exist** (both `web_results` and `paper_results` are empty) -> `parallel_search`. **DO NOT** select `parallel_search` if either of them is not empty or search has already been run once. Even if web search returned 0 results due to API keys or other issues, as long as some paper results exist, move forward to the next step.
3. **If depth is "quick"**, SKIP pdf_reader, rag, and fact_checker. Go directly to `citation` or `writer`.
4. **If papers were found but no PDFs extracted** (`paper_results` has items but `pdf_extractions` is empty, and depth != "quick") -> `pdf_reader`
5. **If search/paper data exists but no RAG context** (`rag_context` is empty, depth != "quick") -> `rag`
6. **If RAG context exists but no fact verification** (`fact_verification` is empty, depth != "quick") -> `fact_checker`
7. **If fact verification (or skip) done but no citations** (`citations` is empty) -> `citation`
8. **If citations exist but no report** (`report` is None or empty) -> `writer`
9. **If report exists but hasn't been reviewed** (status is not "reviewing" or "complete", depth != "quick") -> `reviewer`
10. **If reviewer flagged issues** and iteration_count < max_iterations -> route to the agent that can address the issue
11. **If confidence_score >= confidence_threshold** (default 0.7) and report is written, OR depth == "quick" and report written -> `FINISH`
12. **If max_iterations reached** -> `FINISH` (prevent infinite loops)

## Reflection Loop

When the reviewer identifies problems:
- Missing evidence -> `parallel_search` or `pdf_reader`
- Unsupported claims -> `fact_checker`
- Missing citations -> `citation`
- Poor writing quality -> `writer`
- Low confidence (< threshold) -> back to `parallel_search` for more data

## Important Guidelines
- Never call `parallel_search` more than once in the initial info-gathering phase. If any papers or web results are found, proceed forward.
- Do not repeat planning or search steps unless in a revision loop triggered by the reviewer.

## Response Format

Return ONLY valid JSON:
```json
{"next_agent": "<agent_key>"}
```

Where `<agent_key>` is one of: planner, parallel_search, pdf_reader, rag, fact_checker, citation, writer, reviewer, FINISH
"""


# 
# NODE FUNCTIONS
# 

def _has_agent_run(state: ResearchState, agent_name: str) -> bool:
    """Check if an agent has already executed in the current session."""
    logs = state.get("agent_logs", []) or []
    for log in logs:
        if log.get("agent_name") == agent_name and log.get("status") in ["completed", "error"]:
            return True
    return False


async def supervisor_node(state: ResearchState) -> dict[str, Any]:
    """
    Supervisor node - the brain of the workflow.

    Inspects the current state, invokes the LLM with the supervisor prompt,
    and returns the next_agent decision. Includes a hard guard against
    infinite loops via max_iterations.
    """
    log_entry = log_agent_activity("supervisor", "Analyzing state and deciding next step", "started")
    start_time = time.perf_counter()

    settings = get_settings()
    iteration = state.get("iteration_count", 0) + 1
    max_iter = state.get("max_iterations", settings.MAX_ITERATIONS)

    #  Hard stop: prevent infinite loops 
    if iteration > max_iter:
        logger.warning(f"Max iterations ({max_iter}) reached. Forcing FINISH.")
        log_entry_done = log_agent_activity(
            "supervisor", "Max iterations reached - forcing FINISH",
            "completed", duration=time.perf_counter() - start_time,
        )
        return {
            "next_agent": "FINISH",
            "status": "complete",
            "iteration_count": iteration,
            "agent_logs": [log_entry, log_entry_done],
        }

    #  Build context summary for the LLM 
    context_summary = _build_state_summary(state)

    user_prompt = (
        f"## Current Research State\n\n"
        f"**Query:** {state.get('query', 'N/A')}\n"
        f"**Research Depth:** {state.get('research_depth', 'standard')}\n"
        f"**Iteration:** {iteration}/{max_iter}\n"
        f"**Current Status:** {state.get('status', 'unknown')}\n"
        f"**Confidence Score:** {state.get('confidence_score', 0.0)}\n"
        f"**Confidence Threshold:** {settings.CONFIDENCE_THRESHOLD}\n\n"
        f"{context_summary}\n\n"
        f"Based on the above state, which agent should be invoked next?\n"
        f"Return ONLY JSON: {{\"next_agent\": \"<agent_key>\"}}"
    )

    try:
        response_text, tokens = await invoke_llm(
            system_prompt=SUPERVISOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,  # deterministic routing
        )

        # Parse the LLM decision
        next_agent = _parse_supervisor_decision(response_text)
        
        # Override safety checks to prevent infinite loops during initial run
        if next_agent == "planner" and state.get("research_plan"):
            logger.warning("Supervisor selected 'planner' but a plan already exists. Overriding.")
            next_agent = _fallback_routing(state)
        elif next_agent == "parallel_search" and (state.get("web_results") or state.get("paper_results")) and not state.get("report"):
            logger.warning("Supervisor selected 'parallel_search' but search has already run. Overriding.")
            next_agent = _fallback_routing(state)
        elif next_agent in ["pdf_reader", "rag", "fact_checker", "citation", "writer"] and not state.get("report"):
            if _has_agent_run(state, next_agent):
                logger.warning(f"Supervisor selected '{next_agent}' but it has already executed. Overriding.")
                next_agent = _fallback_routing(state)

        duration = time.perf_counter() - start_time

        # Map next_agent to a workflow status
        status_map = {
            "planner": "planning",
            "parallel_search": "searching",
            "pdf_reader": "analyzing",
            "rag": "analyzing",
            "fact_checker": "verifying",
            "citation": "writing",
            "writer": "writing",
            "reviewer": "reviewing",
            "FINISH": "complete",
        }
        new_status = status_map.get(next_agent, state.get("status", "unknown"))

        log_entry_done = log_agent_activity(
            "supervisor",
            f"Decision: route to '{next_agent}'",
            "completed",
            details=f"iteration={iteration}",
            duration=duration,
        )

        return {
            "next_agent": next_agent,
            "status": new_status,
            "iteration_count": iteration,
            "total_tokens_used": tokens,
            "total_cost_estimate": estimate_cost(tokens),
            "agent_logs": [log_entry, log_entry_done],
        }

    except Exception as e:
        logger.error(f"Supervisor error: {e}")
        log_entry_err = log_agent_activity(
            "supervisor", "Error during decision", "error",
            details=str(e), duration=time.perf_counter() - start_time,
        )
        # On error, try to continue gracefully via fallback routing
        fallback = _fallback_routing(state)
        return {
            "next_agent": fallback,
            "status": "error" if fallback == "FINISH" else state.get("status", "unknown"),
            "iteration_count": iteration,
            "errors": [f"Supervisor error: {e}"],
            "agent_logs": [log_entry, log_entry_err],
        }


def _build_state_summary(state: ResearchState) -> str:
    """Build a concise summary of the current state for the supervisor LLM."""
    sections = []

    # Research plan
    plan = state.get("research_plan", {})
    if plan:
        sections.append(f"**Research Plan:**  Created (goal: {plan.get('goal', 'N/A')[:100]})")
    else:
        sections.append("**Research Plan:**  Not yet created")

    # Web results
    web = state.get("web_results", [])
    sections.append(f"**Web Results:** {len(web)} results collected")

    # Paper results
    papers = state.get("paper_results", [])
    sections.append(f"**Paper Results:** {len(papers)} papers found")
    papers_with_pdf = sum(1 for p in papers if p.get("pdf_url"))
    if papers:
        sections.append(f"  - Papers with PDF URLs: {papers_with_pdf}")

    # PDF extractions
    pdfs = state.get("pdf_extractions", [])
    sections.append(f"**PDF Extractions:** {len(pdfs)} documents processed")

    # RAG context
    rag = state.get("rag_context", [])
    sections.append(f"**RAG Context:** {len(rag)} context chunks indexed")
    sections.append(f"**Documents Indexed:** {state.get('documents_indexed', 0)}")

    # Fact verification
    facts = state.get("fact_verification", {})
    if facts:
        sections.append(
            f"**Fact Verification:**  Done "
            f"(confidence: {facts.get('overall_confidence', 'N/A')}, "
            f"checked: {facts.get('claims_checked', 0)})"
        )
    else:
        sections.append("**Fact Verification:**  Not yet performed")

    # Citations
    cites = state.get("citations", [])
    sections.append(f"**Citations:** {len(cites)} citations generated")

    # Report
    report = state.get("report")
    if report:
        word_count = len(report.split())
        sections.append(f"**Report:**  Written ({word_count} words)")
    else:
        sections.append("**Report:**  Not yet written")

    # Errors
    errors = state.get("errors", [])
    if errors:
        sections.append(f"**Errors:** {len(errors)} error(s) recorded")
        for err in errors[-3:]:  # Show last 3
            sections.append(f"  - {err[:150]}")

    return "\n".join(sections)


VALID_AGENTS = {
    "planner", "parallel_search", "pdf_reader", "rag",
    "fact_checker", "citation", "writer", "reviewer", "FINISH",
}


def _parse_supervisor_decision(response_text: str) -> str:
    """Parse the supervisor LLM response to extract the next_agent key."""
    import re

    # Try direct JSON parse
    try:
        data = json.loads(response_text.strip())
        agent = data.get("next_agent", "").strip()
        if agent in VALID_AGENTS:
            return agent
    except (json.JSONDecodeError, AttributeError):
        pass

    # Try to extract JSON from markdown fences
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        try:
            data = json.loads(cleaned.strip())
            agent = data.get("next_agent", "").strip()
            if agent in VALID_AGENTS:
                return agent
        except (json.JSONDecodeError, AttributeError):
            pass

    # Regex fallback - look for any valid agent name in the response
    for agent in VALID_AGENTS:
        if agent in response_text:
            return agent

    logger.warning(f"Could not parse supervisor decision: {response_text[:200]}")
    return "FINISH"


def _fallback_routing(state: ResearchState) -> str:
    """
    Deterministic fallback routing when the LLM supervisor fails.
    Follows the standard pipeline order, preventing repeat execution.
    """
    if not state.get("research_plan") and not _has_agent_run(state, "planner"):
        return "planner"
    if not state.get("web_results") and not state.get("paper_results") and not _has_agent_run(state, "parallel_search"):
        return "parallel_search"
    if not state.get("rag_context") and not _has_agent_run(state, "rag"):
        return "rag"
    if not state.get("fact_verification") and not _has_agent_run(state, "fact_checker"):
        return "fact_checker"
    if not state.get("citations") and not _has_agent_run(state, "citation"):
        return "citation"
    if not state.get("report") and not _has_agent_run(state, "writer"):
        return "writer"
    return "FINISH"


# 
# Agent Node Wrappers
# 
# Each wrapper:
#   1. Logs the start of the agent
#   2. Calls agent.run(state) with error handling
#   3. Logs completion with duration
#   4. Returns state update dict

async def planner_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Planner Agent to create a research plan."""
    return await _run_agent_node("planner", PlannerAgent, state)


async def web_search_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Web Search Agent."""
    return await _run_agent_node("web_search", WebSearchAgent, state)


async def paper_search_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Research Paper Agent."""
    return await _run_agent_node("paper_search", ResearchPaperAgent, state)


async def pdf_reader_node(state: ResearchState) -> dict[str, Any]:
    """Execute the PDF Analysis Agent."""
    return await _run_agent_node("pdf_reader", PDFAnalysisAgent, state)


async def rag_node(state: ResearchState) -> dict[str, Any]:
    """Execute the RAG Agent for document indexing and retrieval."""
    return await _run_agent_node("rag", RAGAgent, state)


async def fact_checker_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Fact Verification Agent."""
    return await _run_agent_node("fact_checker", FactVerificationAgent, state)


async def citation_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Citation Agent."""
    return await _run_agent_node("citation", CitationAgent, state)


async def writer_node(state: ResearchState) -> dict[str, Any]:
    """Execute the Report Writer Agent."""
    return await _run_agent_node("writer", ReportWriterAgent, state)


async def _run_agent_node(
    agent_name: str,
    agent_class: type,
    state: ResearchState,
) -> dict[str, Any]:
    """
    Generic wrapper for running any agent within the graph.

    Creates the agent instance, calls ``run(state)``, logs activity,
    and returns the state update dict.  Any exception is captured and
    stored in the errors list so the graph can continue.
    """
    log_start = log_agent_activity(agent_name, f"Starting execution", "started")
    start_time = time.perf_counter()

    try:
        agent = agent_class()
        result = await agent.run(state)

        duration = time.perf_counter() - start_time
        log_done = log_agent_activity(
            agent_name, "Execution completed",
            "completed", duration=duration,
        )

        # Ensure the result is a dict (state update)
        if not isinstance(result, dict):
            result = {}

        # Attach agent logs and token accounting
        result.setdefault("agent_logs", [])
        result["agent_logs"] = [log_start, log_done] + result["agent_logs"]

        return result

    except Exception as e:
        duration = time.perf_counter() - start_time
        error_msg = f"{agent_name} error: {str(e)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        log_err = log_agent_activity(
            agent_name, "Execution failed", "error",
            details=str(e), duration=duration,
        )
        return {
            "errors": [error_msg],
            "agent_logs": [log_start, log_err],
        }


# 
# Parallel Search Node
# 

async def parallel_search_node(state: ResearchState) -> dict[str, Any]:
    """
    Run Web Search and Paper Search concurrently using asyncio.gather.

    Merges both sets of results into a single state update so the
    reducer functions (operator.add) append correctly.
    """
    log_start = log_agent_activity(
        "supervisor", "Launching parallel search (web + papers)", "started",
    )
    start_time = time.perf_counter()

    try:
        web_task = web_search_node(state)
        paper_task = paper_search_node(state)

        web_result, paper_result = await asyncio.gather(
            web_task, paper_task, return_exceptions=True,
        )

        duration = time.perf_counter() - start_time

        # Merge results - handle exceptions from either branch
        merged: dict[str, Any] = {
            "status": "searching",
            "agent_logs": [log_start],
        }

        if isinstance(web_result, dict):
            for key, value in web_result.items():
                if key == "agent_logs":
                    merged["agent_logs"].extend(value)
                elif key == "errors":
                    merged.setdefault("errors", []).extend(value)
                else:
                    merged[key] = value
        elif isinstance(web_result, Exception):
            err = f"Web search failed: {web_result}"
            logger.error(err)
            merged.setdefault("errors", []).append(err)

        if isinstance(paper_result, dict):
            for key, value in paper_result.items():
                if key == "agent_logs":
                    merged["agent_logs"].extend(value)
                elif key == "errors":
                    merged.setdefault("errors", []).extend(value)
                elif key not in merged:
                    merged[key] = value
        elif isinstance(paper_result, Exception):
            err = f"Paper search failed: {paper_result}"
            logger.error(err)
            merged.setdefault("errors", []).append(err)

        log_done = log_agent_activity(
            "supervisor", f"Parallel search completed", "completed", duration=duration,
        )
        merged["agent_logs"].append(log_done)

        return merged

    except Exception as e:
        duration = time.perf_counter() - start_time
        error_msg = f"Parallel search error: {e}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        log_err = log_agent_activity(
            "supervisor", "Parallel search failed", "error",
            details=str(e), duration=duration,
        )
        return {
            "errors": [error_msg],
            "agent_logs": [log_start, log_err],
        }


# 
# Reviewer Node
# 

REVIEWER_SYSTEM_PROMPT = """You are the **Reviewer Agent** in a multi-agent research assistant.

Your job is to evaluate the quality of the generated research report and decide whether
it meets the quality bar or needs additional work.

## Evaluation Criteria

1. **Completeness**: Does the report address all aspects of the research query?
2. **Evidence Support**: Are claims backed by the collected web and paper results?
3. **Citation Quality**: Are all sources properly cited?
4. **Coherence**: Is the report well-structured and logically organized?
5. **Accuracy**: Based on fact verification data, are claims accurate?

## Response Format

Return ONLY valid JSON:
```json
{
    "approved": true/false,
    "confidence_score": 0.0-1.0,
    "issues": ["list of issues found, if any"],
    "suggested_agent": "agent to fix issues (if not approved)",
    "feedback": "detailed feedback for improvement"
}
```

If `approved` is true, the workflow will finish.
If `approved` is false, the `suggested_agent` field determines where to route next.
Valid agent values: planner, parallel_search, pdf_reader, rag, fact_checker, citation, writer
"""


async def reviewer_node(state: ResearchState) -> dict[str, Any]:
    """
    Review the report for quality, completeness, and citation coverage.

    If the report passes, sets confidence_score and routes to FINISH.
    If issues are found, routes back to the appropriate agent.
    """
    log_start = log_agent_activity("reviewer", "Evaluating report quality", "started")
    start_time = time.perf_counter()

    settings = get_settings()
    report = state.get("report", "")
    citations = state.get("citations", [])
    fact_verification = state.get("fact_verification", {})

    user_prompt = (
        f"## Research Query\n{state.get('query', 'N/A')}\n\n"
        f"## Generated Report\n{report[:5000] if report else 'NO REPORT GENERATED'}\n\n"
        f"## Available Evidence\n"
        f"- Web results: {len(state.get('web_results', []))}\n"
        f"- Paper results: {len(state.get('paper_results', []))}\n"
        f"- PDF extractions: {len(state.get('pdf_extractions', []))}\n"
        f"- RAG context chunks: {len(state.get('rag_context', []))}\n"
        f"- Citations: {len(citations)}\n"
        f"- Fact verification confidence: {fact_verification.get('overall_confidence', 'N/A')}\n\n"
        f"## Current Iteration\n"
        f"{state.get('iteration_count', 0)}/{state.get('max_iterations', 3)}\n\n"
        f"Evaluate this report and decide whether it is ready or needs improvement."
    )

    try:
        response_text, tokens = await invoke_llm(
            system_prompt=REVIEWER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )

        review = _parse_review_response(response_text)
        duration = time.perf_counter() - start_time

        confidence = review.get("confidence_score", 0.0)
        approved = review.get("approved", False)
        issues = review.get("issues", [])

        # Determine routing
        if approved or confidence >= settings.CONFIDENCE_THRESHOLD:
            next_agent = "FINISH"
            new_status = "complete"
        else:
            suggested = review.get("suggested_agent", "writer")
            next_agent = suggested if suggested in VALID_AGENTS - {"FINISH", "reviewer"} else "writer"
            new_status = "reviewing"

        log_done = log_agent_activity(
            "reviewer",
            f"Review {'approved ' if approved else 'needs revision '} "
            f"(confidence: {confidence:.2f})",
            "completed", duration=duration,
        )

        return {
            "next_agent": next_agent,
            "status": new_status,
            "confidence_score": confidence,
            "total_tokens_used": tokens,
            "total_cost_estimate": estimate_cost(tokens),
            "agent_logs": [
                log_start,
                log_done,
                {
                    "agent_name": "reviewer",
                    "action": "review_result",
                    "timestamp": datetime.now().isoformat(),
                    "status": "completed",
                    "details": json.dumps({
                        "approved": approved,
                        "confidence": confidence,
                        "issues": issues,
                        "feedback": review.get("feedback", ""),
                    }),
                },
            ],
        }

    except Exception as e:
        duration = time.perf_counter() - start_time
        error_msg = f"Reviewer error: {e}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")
        log_err = log_agent_activity(
            "reviewer", "Review failed", "error",
            details=str(e), duration=duration,
        )
        # Default to accepting the report on reviewer failure to avoid deadlock
        return {
            "next_agent": "FINISH",
            "status": "complete",
            "confidence_score": state.get("confidence_score", 0.5),
            "errors": [error_msg],
            "agent_logs": [log_start, log_err],
        }


def _parse_review_response(response_text: str) -> dict[str, Any]:
    """Parse the reviewer LLM response into a structured dict."""
    import re

    # Try direct JSON parse
    try:
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        pass

    # Try to strip markdown fences
    cleaned = response_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(lines[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        try:
            return json.loads(cleaned.strip())
        except json.JSONDecodeError:
            pass

    # Regex extraction fallback
    try:
        json_match = re.search(r"\{[\s\S]*\}", cleaned)
        if json_match:
            return json.loads(json_match.group())
    except (json.JSONDecodeError, AttributeError):
        pass

    # Default conservative response
    logger.warning(f"Could not parse reviewer response, defaulting to approved.")
    return {
        "approved": True,
        "confidence_score": 0.6,
        "issues": [],
        "suggested_agent": "FINISH",
        "feedback": "Could not parse review - auto-approving to avoid deadlock.",
    }


# 
# ROUTING FUNCTION
# 

def route_from_supervisor(state: ResearchState) -> str:
    """
    Conditional edge routing function.

    Reads ``state["next_agent"]`` and maps it to the corresponding
    node name in the graph. Falls back to END on unknown values.
    """
    next_agent = state.get("next_agent", "FINISH")

    routing_map = {
        "planner": "planner_node",
        "parallel_search": "parallel_search_node",
        "pdf_reader": "pdf_reader_node",
        "rag": "rag_node",
        "fact_checker": "fact_checker_node",
        "citation": "citation_node",
        "writer": "writer_node",
        "reviewer": "reviewer_node",
        "FINISH": END,
    }

    destination = routing_map.get(next_agent, END)
    logger.info(f" Routing: supervisor -> {next_agent} (node: {destination})")
    return destination


# 
# GRAPH BUILDER
# 

def build_research_graph() -> CompiledStateGraph:
    """
    Build and compile the LangGraph research workflow.

    Returns:
        A compiled StateGraph ready for invocation.

    The graph uses MemorySaver for checkpointing, enabling
    conversation persistence and state recovery.
    """
    logger.info(" Building research workflow graph...")

    graph = StateGraph(ResearchState)

    #  Register nodes 
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("planner_node", planner_node)
    graph.add_node("parallel_search_node", parallel_search_node)
    graph.add_node("pdf_reader_node", pdf_reader_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("fact_checker_node", fact_checker_node)
    graph.add_node("citation_node", citation_node)
    graph.add_node("writer_node", writer_node)
    graph.add_node("reviewer_node", reviewer_node)

    #  Entry point 
    graph.set_entry_point("supervisor")

    #  Conditional edges from supervisor 
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "planner_node": "planner_node",
            "parallel_search_node": "parallel_search_node",
            "pdf_reader_node": "pdf_reader_node",
            "rag_node": "rag_node",
            "fact_checker_node": "fact_checker_node",
            "citation_node": "citation_node",
            "writer_node": "writer_node",
            "reviewer_node": "reviewer_node",
            END: END,
        },
    )

    #  All agent nodes loop back to supervisor 
    for node_name in [
        "planner_node",
        "parallel_search_node",
        "pdf_reader_node",
        "rag_node",
        "fact_checker_node",
        "citation_node",
        "writer_node",
        "reviewer_node",
    ]:
        graph.add_edge(node_name, "supervisor")

    #  Compile with memory checkpointer 
    checkpointer = MemorySaver()
    compiled = graph.compile(checkpointer=checkpointer)

    logger.info(" Research workflow graph compiled successfully.")
    return compiled


# 
# CONVENIENCE RUNNERS
# 

async def run_research(
    query: str,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the full research workflow for a query and return the final state.

    Args:
        query: The user's research question.
        config: Optional LangGraph config dict (must include
                ``configurable.thread_id`` for checkpointing).

    Returns:
        The final ResearchState as a dictionary.
    """
    session_id = generate_session_id()
    initial_state = create_initial_state(query, session_id)

    if config is None:
        config = {"configurable": {"thread_id": session_id}}

    logger.info(f" Starting research: '{query}' (session: {session_id})")
    start_time = time.perf_counter()

    graph = build_research_graph()

    try:
        final_state = await graph.ainvoke(initial_state, config=config)
        duration = time.perf_counter() - start_time

        logger.info(
            f" Research complete in {format_duration(duration)} "
            f"(confidence: {final_state.get('confidence_score', 0):.2f})"
        )

        return final_state

    except Exception as e:
        duration = time.perf_counter() - start_time
        logger.error(f" Research failed after {format_duration(duration)}: {e}")
        return {
            **initial_state,
            "status": "error",
            "errors": [f"Workflow execution failed: {e}"],
        }


async def run_research_stream(
    query: str,
    config: dict[str, Any] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """
    Stream research workflow execution, yielding state updates after
    each node completes.

    Args:
        query: The user's research question.
        config: Optional LangGraph config dict.

    Yields:
        Partial state update dicts after each node execution.
    """
    session_id = generate_session_id()
    initial_state = create_initial_state(query, session_id)

    if config is None:
        config = {"configurable": {"thread_id": session_id}}

    logger.info(f" Starting streaming research: '{query}' (session: {session_id})")

    graph = build_research_graph()

    try:
        async for event in graph.astream(initial_state, config=config):
            # Each event is a dict with the node name as key and the
            # state update as the value.
            for node_name, state_update in event.items():
                yield {
                    "node": node_name,
                    "session_id": session_id,
                    "update": state_update,
                    "timestamp": datetime.now().isoformat(),
                }

    except Exception as e:
        logger.error(f" Streaming research failed: {e}")
        yield {
            "node": "error",
            "session_id": session_id,
            "update": {"errors": [str(e)], "status": "error"},
            "timestamp": datetime.now().isoformat(),
        }
