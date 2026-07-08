"""
FastAPI Backend
===============
Production-quality REST API for the Multi-Agent Research Assistant.

Endpoints
---------
    POST /api/research            - Start a new research task
    GET  /api/research/stream/{id} - SSE stream of agent status updates
    GET  /api/health              - Health check & configuration info
    GET  /api/sessions            - List recent research sessions
    GET  /api/sessions/{id}       - Get session details / results

Run locally::

    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import time
import traceback
from datetime import datetime
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from graph.workflow import build_research_graph, run_research, run_research_stream
from graph.state import create_initial_state
from models import (
    AgentStatusUpdate,
    ResearchRequest,
    ResearchResponse,
    Citation,
)
from utils.config import get_settings
from utils.helpers import generate_session_id, format_duration, estimate_cost
from utils.logger import get_logger

logger = get_logger(__name__)


# 
# APPLICATION SETUP
# 

app = FastAPI(
    title="Multi-Agent Research Assistant API",
    description=(
        "Production REST API for an AI-powered research assistant "
        "that orchestrates multiple specialized agents through a "
        "LangGraph workflow to produce cited, fact-checked research reports."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

#  CORS - allow Streamlit and other frontends 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 
# IN-MEMORY SESSION STORE
# 
# In production, swap this for Redis / PostgreSQL / etc.

_sessions: dict[str, dict[str, Any]] = {}


def _store_session(session_id: str, data: dict[str, Any]) -> None:
    """Persist a session result in the in-memory store."""
    _sessions[session_id] = {
        "session_id": session_id,
        "query": data.get("query", ""),
        "status": data.get("status", "unknown"),
        "report": data.get("report"),
        "confidence_score": data.get("confidence_score", 0.0),
        "citations": data.get("citations", []),
        "web_results_count": len(data.get("web_results", [])),
        "paper_results_count": len(data.get("paper_results", [])),
        "errors": data.get("errors", []),
        "agent_logs": data.get("agent_logs", []),
        "total_tokens_used": data.get("total_tokens_used", 0),
        "total_cost_estimate": data.get("total_cost_estimate", 0.0),
        "created_at": data.get("execution_start_time", datetime.now().isoformat()),
        "completed_at": datetime.now().isoformat(),
    }


# 
# ERROR HANDLING MIDDLEWARE
# 

@app.middleware("http")
async def error_handling_middleware(request: Request, call_next):
    """Global error handler that catches unhandled exceptions."""
    try:
        response = await call_next(request)
        return response
    except Exception as exc:
        logger.error(f"Unhandled error on {request.method} {request.url}: {exc}")
        logger.error(traceback.format_exc())
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "Internal server error",
                "error": str(exc),
                "path": str(request.url),
                "timestamp": datetime.now().isoformat(),
            },
        )


# 
# STARTUP EVENT
# 

@app.on_event("startup")
async def startup_event():
    """Validate configuration on startup and log readiness."""
    settings = get_settings()
    issues = settings.validate()

    if issues:
        for issue in issues:
            logger.warning(f"[WARN]  Config issue: {issue}")
        logger.warning(
            "The API is starting with configuration warnings. "
            "Some features may not work until issues are resolved."
        )
    else:
        logger.info("[OK] Configuration validated - all API keys present.")

    logger.info(
        f"[START] Research Assistant API v1.0.0 started | "
        f"Model: {settings.GEMINI_MODEL} | "
        f"Max iterations: {settings.MAX_ITERATIONS}"
    )


# 
# ENDPOINTS
# 


# 
# POST /api/research - Run a new research task
# 

@app.post(
    "/api/research",
    response_model=ResearchResponse,
    status_code=status.HTTP_200_OK,
    summary="Start a new research task",
    description=(
        "Submits a research query to the multi-agent workflow. "
        "The system will plan, search, analyze, verify, and write "
        "a comprehensive research report."
    ),
)
async def start_research(request: ResearchRequest):
    """
    Execute the full LangGraph research workflow for the given query.

    The endpoint blocks until the workflow completes. For real-time
    progress updates, use the ``/api/research/stream/{session_id}``
    SSE endpoint after starting the task.
    """
    logger.info(f" New research request: '{request.query}'")
    start_time = time.perf_counter()

    session_id = generate_session_id()

    try:
        # Build config with user-supplied overrides
        config = {"configurable": {"thread_id": session_id}}

        # Patch initial state with user preferences
        initial_state = create_initial_state(request.query, session_id)
        initial_state["max_iterations"] = request.max_iterations

        # Execute the workflow
        graph = build_research_graph()
        final_state = await graph.ainvoke(initial_state, config=config)

        duration = time.perf_counter() - start_time

        # Determine agents used from logs
        agents_used = list({
            log.get("agent_name", "unknown")
            for log in final_state.get("agent_logs", [])
            if isinstance(log, dict)
        })

        # Build citation models
        raw_citations = final_state.get("citations", [])
        citation_objects = []
        for c in raw_citations:
            try:
                if isinstance(c, dict):
                    citation_objects.append(Citation(**c))
                elif isinstance(c, Citation):
                    citation_objects.append(c)
            except Exception:
                pass

        total_sources = (
            len(final_state.get("web_results", []))
            + len(final_state.get("paper_results", []))
        )

        response = ResearchResponse(
            session_id=session_id,
            query=request.query,
            report=final_state.get("report", "Report generation failed.") or "Report generation failed.",
            citations=citation_objects,
            confidence_score=final_state.get("confidence_score", 0.0),
            agents_used=agents_used,
            total_sources=total_sources,
            execution_time_seconds=round(duration, 2),
            tokens_used=final_state.get("total_tokens_used", 0),
            cost_estimate=final_state.get("total_cost_estimate", 0.0),
            status=final_state.get("status", "complete"),
        )

        # Store session for later retrieval
        _store_session(session_id, final_state)

        logger.info(
            f"[OK] Research complete: session={session_id}, "
            f"duration={format_duration(duration)}, "
            f"confidence={response.confidence_score:.2f}"
        )

        return response

    except Exception as e:
        duration = time.perf_counter() - start_time
        logger.error(f"[ERR] Research failed: {e}\n{traceback.format_exc()}")

        # Return a structured error response
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error": str(e),
                "session_id": session_id,
                "query": request.query,
                "execution_time_seconds": round(duration, 2),
                "message": "Research workflow encountered an error.",
            },
        )


# 
# GET /api/research/stream/{session_id} - SSE
# 

@app.get(
    "/api/research/stream/{session_id}",
    summary="Stream agent status updates via SSE",
    description=(
        "Opens a Server-Sent Events stream that yields real-time "
        "AgentStatusUpdate events as each agent executes."
    ),
)
async def stream_research(session_id: str, query: str = ""):
    """
    Stream research progress using Server-Sent Events.

    The client should open an ``EventSource`` connection to this
    endpoint. Each event contains an ``AgentStatusUpdate`` payload.

    Query parameter ``query`` is required to start a new streaming
    research session. If omitted, the endpoint attempts to resume
    from an existing session.
    """
    if not query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query parameter 'query' is required to start a streaming session.",
        )

    async def event_generator():
        """Async generator producing SSE-formatted events."""
        try:
            # Emit initial event
            start_event = AgentStatusUpdate(
                agent_name="system",
                status="started",
                message=f"Research started for: {query}",
                progress=0.0,
            )
            yield f"data: {start_event.model_dump_json()}\n\n"

            config = {"configurable": {"thread_id": session_id}}
            node_count = 0
            total_nodes_estimate = 10  # rough estimate for progress calculation

            async for event in run_research_stream(query, config):
                node_count += 1
                node_name = event.get("node", "unknown")
                update = event.get("update", {})

                # Calculate approximate progress
                progress = min(node_count / total_nodes_estimate, 0.95)

                # Extract status info from the update
                agent_status = update.get("status", "running")
                errors = update.get("errors", [])

                if errors:
                    message = f"Error in {node_name}: {errors[-1][:200]}"
                    agent_status = "error"
                else:
                    message = f"Agent '{node_name}' completed"

                status_update = AgentStatusUpdate(
                    agent_name=node_name,
                    status=agent_status,
                    message=message,
                    progress=round(progress, 2),
                )
                yield f"data: {status_update.model_dump_json()}\n\n"

                # Small delay to avoid overwhelming the client
                await asyncio.sleep(0.05)

            # Final event
            done_event = AgentStatusUpdate(
                agent_name="system",
                status="complete",
                message="Research workflow completed",
                progress=1.0,
            )
            yield f"data: {done_event.model_dump_json()}\n\n"

        except Exception as e:
            logger.error(f"SSE stream error: {e}")
            error_event = AgentStatusUpdate(
                agent_name="system",
                status="error",
                message=f"Stream error: {str(e)[:200]}",
                progress=0.0,
            )
            yield f"data: {error_event.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )


# 
# GET /api/health - Health check
# 

@app.get(
    "/api/health",
    summary="Health check",
    description="Returns API status, configuration info, and readiness.",
)
async def health_check():
    """
    Health check endpoint.

    Returns the API status, model configuration, and any
    configuration warnings. Useful for monitoring and
    deployment readiness checks.
    """
    settings = get_settings()
    issues = settings.validate()

    return {
        "status": "healthy" if not issues else "degraded",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
        "configuration": {
            "model": settings.GEMINI_MODEL,
            "embedding_model": settings.EMBEDDING_MODEL,
            "max_iterations": settings.MAX_ITERATIONS,
            "max_search_results": settings.MAX_SEARCH_RESULTS,
            "max_papers": settings.MAX_PAPERS,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        },
        "api_keys": {
            "gemini": "configured" if settings.GEMINI_API_KEY and not settings.GEMINI_API_KEY.startswith("your-") else "missing",
            "tavily": "configured" if settings.TAVILY_API_KEY and not settings.TAVILY_API_KEY.startswith("your-") else "missing",
        },
        "issues": issues,
        "active_sessions": len(_sessions),
    }


# 
# GET /api/sessions - List recent sessions
# 

@app.get(
    "/api/sessions",
    summary="List recent research sessions",
    description="Returns a list of all stored research sessions with basic metadata.",
)
async def list_sessions(limit: int = 20, offset: int = 0):
    """
    List recent research sessions with pagination.

    Returns metadata about each session (query, status, confidence)
    without the full report or detailed logs.
    """
    # Sort sessions by created_at descending
    sorted_sessions = sorted(
        _sessions.values(),
        key=lambda s: s.get("created_at", ""),
        reverse=True,
    )

    # Paginate
    paginated = sorted_sessions[offset : offset + limit]

    # Return lightweight summaries
    summaries = []
    for s in paginated:
        summaries.append({
            "session_id": s["session_id"],
            "query": s.get("query", ""),
            "status": s.get("status", "unknown"),
            "confidence_score": s.get("confidence_score", 0.0),
            "web_results_count": s.get("web_results_count", 0),
            "paper_results_count": s.get("paper_results_count", 0),
            "total_tokens_used": s.get("total_tokens_used", 0),
            "total_cost_estimate": s.get("total_cost_estimate", 0.0),
            "created_at": s.get("created_at", ""),
            "completed_at": s.get("completed_at", ""),
            "has_errors": bool(s.get("errors")),
        })

    return {
        "total": len(_sessions),
        "limit": limit,
        "offset": offset,
        "sessions": summaries,
    }


# 
# GET /api/sessions/{session_id} - Session details
# 

@app.get(
    "/api/sessions/{session_id}",
    summary="Get session details and results",
    description="Returns full details for a specific research session, including report and logs.",
)
async def get_session(session_id: str):
    """
    Retrieve full details for a specific research session.

    Returns the complete report, citations, agent logs, and
    any errors that occurred during execution.
    """
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )

    return session


# 
# ENTRYPOINT
# 

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    logger.info("Starting Research Assistant API server...")

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower(),
    )
