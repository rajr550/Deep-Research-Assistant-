"""
Research State Definition
=========================
Central state schema for the LangGraph multi-agent workflow.
All agents read from and write to this shared state.

The state uses Annotated types with reducer functions to handle
concurrent updates from parallel agent execution.
"""

from __future__ import annotations

import operator
from datetime import datetime
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from utils.config import get_settings


def merge_dicts(left: dict | None, right: dict | None) -> dict:
    """Merge two dictionaries, with right taking precedence."""
    if left is None:
        return right or {}
    if right is None:
        return left
    return {**left, **right}


def sum_values(left: float | int, right: float | int) -> float | int:
    """Sum two numeric values (used as a reducer for token/cost accumulators)."""
    return (left or 0) + (right or 0)


class ResearchState(TypedDict):
    """
    Central state for the multi-agent research workflow.

    This state is shared across all agents in the LangGraph graph.
    Each agent reads relevant fields, performs its task, and updates
    specific fields. Annotated types with reducers handle concurrent
    updates from parallel execution (e.g., web_results and paper_results
    being populated simultaneously).

    Control Flow:
        The `next_agent` field is set by the Supervisor to route
        execution to the appropriate agent. The `status` field
        tracks the overall workflow progress.
    """

    # ===== Core Input =====
    messages: Annotated[list[BaseMessage], add_messages]
    query: str
    session_id: str

    # ===== Planning =====
    research_plan: Annotated[dict, merge_dicts]
    research_depth: str  # quick, standard, or deep

    # ===== Search Results (Parallel Reducers) =====
    web_results: Annotated[list[dict], operator.add]
    paper_results: Annotated[list[dict], operator.add]

    # ===== Document Processing =====
    pdf_extractions: Annotated[list[dict], operator.add]

    # ===== RAG Context =====
    rag_context: list[str]
    documents_indexed: int

    # ===== Verification =====
    fact_verification: Annotated[dict, merge_dicts]

    # ===== Citations =====
    citations: Annotated[list[dict], operator.add]

    # ===== Report =====
    report: Optional[str]
    report_sections: Annotated[list[dict], operator.add]

    # ===== Workflow Control =====
    next_agent: str
    status: str  # planning | searching | analyzing | verifying | writing | reviewing | complete | error
    confidence_score: float
    iteration_count: int
    max_iterations: int

    # ===== Observability =====
    agent_logs: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
    execution_start_time: Optional[str]
    total_tokens_used: Annotated[int, sum_values]
    total_cost_estimate: Annotated[float, sum_values]


def create_initial_state(query: str, session_id: str = "") -> dict[str, Any]:
    """
    Create a fresh initial state for a new research query.

    Args:
        query: The user's research question.
        session_id: Unique session identifier for memory persistence.

    Returns:
        Dictionary with all state fields initialized to defaults.
    """
    if not session_id:
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    return {
        "messages": [],
        "query": query,
        "session_id": session_id,
        "research_plan": {},
        "research_depth": "standard",
        "web_results": [],
        "paper_results": [],
        "pdf_extractions": [],
        "rag_context": [],
        "documents_indexed": 0,
        "fact_verification": {},
        "citations": [],
        "report": None,
        "report_sections": [],
        "next_agent": "planner",
        "status": "planning",
        "confidence_score": 0.0,
        "iteration_count": 0,
        "max_iterations": get_settings().MAX_ITERATIONS,
        "agent_logs": [],
        "errors": [],
        "execution_start_time": datetime.now().isoformat(),
        "total_tokens_used": 0,
        "total_cost_estimate": 0.0,
    }
