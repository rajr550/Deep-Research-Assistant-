"""
DeepResearch AI — Streamlit Interface
======================================
A production-quality, dark-themed Streamlit UI for the
multi-agent research assistant powered by LangGraph and Google Gemini.

Run with:
    streamlit run ui/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

# ── Ensure project root is on the path so we can import local modules ──
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from graph.state import create_initial_state  # noqa: E402

# ╔══════════════════════════════════════════════════════════════════╗
# ║  PAGE CONFIG                                                     ║
# ╚══════════════════════════════════════════════════════════════════╝

st.set_page_config(
    page_title="DeepResearch AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ╔══════════════════════════════════════════════════════════════════╗
# ║  CUSTOM CSS — Premium Dark Theme                                 ║
# ╚══════════════════════════════════════════════════════════════════╝

CUSTOM_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Root & Global ── */
:root {
    --bg-primary:    #0a0a0f;
    --bg-secondary:  #12121a;
    --bg-card:       rgba(18, 18, 30, 0.65);
    --border-glass:  rgba(255,255,255,0.06);
    --accent-1:      #7c3aed;
    --accent-2:      #06b6d4;
    --accent-3:      #10b981;
    --accent-error:  #ef4444;
    --text-primary:  #f0f0f5;
    --text-secondary:#94a3b8;
    --glow-purple:   0 0 30px rgba(124,58,237,0.25);
    --glow-cyan:     0 0 30px rgba(6,182,212,0.25);
    --glow-green:    0 0 30px rgba(16,185,129,0.25);
}

html, body, [data-testid="stAppViewContainer"], .main, [data-testid="stApp"] {
    font-family: 'Inter', sans-serif !important;
    background: linear-gradient(165deg, var(--bg-primary) 0%, #0d0d1a 50%, #0a0f1a 100%) !important;
    color: var(--text-primary) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent-1); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent-2); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1a 0%, #12121f 100%) !important;
    border-right: 1px solid var(--border-glass) !important;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown li,
[data-testid="stSidebar"] label {
    color: var(--text-secondary) !important;
    font-size: 0.88rem !important;
}

/* ── Glassmorphism Card ── */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(16px) saturate(180%);
    -webkit-backdrop-filter: blur(16px) saturate(180%);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
}
.glass-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--glow-purple);
}

/* ── Agent Status Cards ── */
.agent-card {
    background: var(--bg-card);
    backdrop-filter: blur(14px);
    border: 1px solid var(--border-glass);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 0.65rem;
    transition: all 0.3s ease;
    position: relative;
    overflow: hidden;
}
.agent-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    border-radius: 14px 0 0 14px;
    background: var(--accent-1);
    opacity: 0.5;
    transition: opacity 0.3s;
}
.agent-card.running::before { opacity: 1; background: var(--accent-2); }
.agent-card.complete::before { opacity: 1; background: var(--accent-3); }
.agent-card.error::before   { opacity: 1; background: var(--accent-error); }

.agent-card.running {
    box-shadow: var(--glow-cyan);
    border-color: rgba(6,182,212,0.2);
}
.agent-card.complete {
    box-shadow: var(--glow-green);
    border-color: rgba(16,185,129,0.15);
}

.agent-name { font-weight: 600; font-size: 0.95rem; margin-bottom: 0.25rem; }
.agent-status { font-size: 0.8rem; color: var(--text-secondary); }

/* ── Status Badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.3px;
    text-transform: uppercase;
}
.badge-waiting  { background: rgba(148,163,184,0.15); color: #94a3b8; }
.badge-running  { background: rgba(6,182,212,0.18);   color: #22d3ee; }
.badge-complete { background: rgba(16,185,129,0.18);  color: #34d399; }
.badge-error    { background: rgba(239,68,68,0.18);   color: #f87171; }

/* ── Gradient Heading ── */
.gradient-text {
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--accent-1), #6d28d9) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.5rem !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 25px rgba(124,58,237,0.45) !important;
}

/* ── Example chip buttons ── */
.chip-btn button {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-glass) !important;
    color: var(--text-secondary) !important;
    font-size: 0.82rem !important;
    border-radius: 999px !important;
    padding: 0.35rem 1rem !important;
    box-shadow: none !important;
}
.chip-btn button:hover {
    border-color: var(--accent-2) !important;
    color: var(--accent-2) !important;
    box-shadow: var(--glow-cyan) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: var(--bg-secondary);
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--accent-1), var(--accent-2)) !important;
    color: white !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

/* ── Progress bar ── */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--accent-1), var(--accent-2), var(--accent-3)) !important;
    border-radius: 999px !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border-glass);
    border-radius: 12px;
    padding: 0.9rem 1.1rem;
}
[data-testid="stMetricLabel"] { color: var(--text-secondary) !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: var(--text-primary) !important; font-weight: 700 !important; }

/* ── Text input ── */
.stTextArea textarea, .stTextInput input {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-glass) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    caret-color: var(--accent-2) !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--accent-1) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.25) !important;
}

/* ── Selectbox / Slider labels ── */
.stSelectbox label, .stSlider label, .stTextArea label, .stTextInput label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
}

/* ── Pulse animation for active agent ── */
@keyframes pulse-glow {
    0%   { box-shadow: 0 0 8px rgba(6,182,212,0.3); }
    50%  { box-shadow: 0 0 20px rgba(6,182,212,0.55); }
    100% { box-shadow: 0 0 8px rgba(6,182,212,0.3); }
}
.agent-card.running { animation: pulse-glow 2s ease-in-out infinite; }

/* ── Confidence Meter ── */
.confidence-meter {
    width: 100%;
    height: 10px;
    background: var(--bg-secondary);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.5rem 0;
}
.confidence-meter .fill {
    height: 100%;
    border-radius: 999px;
    transition: width 1s ease;
}

/* ── Footer Stats ── */
.footer-stats {
    margin-top: 2rem;
    padding-top: 1.5rem;
    border-top: 1px solid var(--border-glass);
}

/* ── Animated spinner replacement ── */
@keyframes spin-gradient {
    0%   { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}
.spinner-ring {
    width: 32px; height: 32px;
    border: 3px solid var(--bg-secondary);
    border-top: 3px solid var(--accent-2);
    border-radius: 50%;
    animation: spin-gradient 0.8s linear infinite;
    display: inline-block;
    vertical-align: middle;
    margin-right: 8px;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu { visibility: hidden; }
footer     { visibility: hidden; }

/* ── Premium UI Enhancements ── */
.stTextArea textarea {
    font-size: 1.05rem !important;
    padding: 1rem !important;
    line-height: 1.5 !important;
    transition: all 0.3s ease !important;
}
.stTextArea textarea:focus {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(124,58,237,0.3) !important;
}
.stTabs [data-baseweb="tab"] {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}

</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ╔══════════════════════════════════════════════════════════════════╗
# ║  AGENT REGISTRY                                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

AGENTS: list[dict[str, str]] = [
    {"key": "planner",        "emoji": "📋", "name": "Planner Agent",        "desc": "Creates research strategy & task plan"},
    {"key": "web_search",     "emoji": "🌐", "name": "Web Search Agent",     "desc": "Searches the web via Tavily API"},
    {"key": "paper_search",   "emoji": "📚", "name": "Paper Search Agent",   "desc": "Retrieves papers from arXiv"},
    {"key": "pdf_reader",     "emoji": "📑", "name": "PDF Analysis Agent",   "desc": "Extracts key findings from PDFs"},
    {"key": "rag",            "emoji": "🧠", "name": "RAG Agent",            "desc": "Indexes & retrieves context chunks"},
    {"key": "fact_checker",   "emoji": "✅", "name": "Fact Checker Agent",   "desc": "Verifies claims across sources"},
    {"key": "citation",       "emoji": "📚", "name": "Citation Agent",       "desc": "Generates APA-format citations"},
    {"key": "writer",         "emoji": "✍️",  "name": "Report Writer Agent",  "desc": "Synthesizes final research report"},
]

STATUS_MAP = {
    "waiting":  ("badge-waiting",  "⏳ Waiting"),
    "running":  ("badge-running",  "⚡ Running"),
    "complete": ("badge-complete", "✅ Complete"),
    "error":    ("badge-error",    "❌ Error"),
}

EXAMPLE_QUERIES = [
    "What are the latest advances in multi-agent AI systems?",
    "Compare transformer architectures for protein folding",
    "How does RLHF improve large language model alignment?",
    "Explain recent breakthroughs in quantum error correction",
]

# ╔══════════════════════════════════════════════════════════════════╗
# ║  SESSION STATE INIT                                              ║
# ╚══════════════════════════════════════════════════════════════════╝


def _init_session_state() -> None:
    """Initialise all session-state keys with defaults."""
    defaults: dict[str, Any] = {
        "search_history": [],
        "current_results": None,
        "agent_statuses": {a["key"]: "waiting" for a in AGENTS},
        "agent_durations": {a["key"]: 0.0 for a in AGENTS},
        "is_running": False,
        "progress": 0.0,
        "settings_model": "Gemini (Flash)",
        "settings_depth": "standard",
        "settings_max_iter": 15,
        "settings_confidence": 0.7,
        "overall_start": None,
        "run_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()

# ╔══════════════════════════════════════════════════════════════════╗
# ║  HELPER RENDERERS                                               ║
# ╚══════════════════════════════════════════════════════════════════╝


def _render_agent_card(agent: dict[str, str]) -> None:
    """Render a single agent status card with glassmorphism styling."""
    key = agent["key"]
    status = st.session_state.agent_statuses.get(key, "waiting")
    css_class = status if status in ("running", "complete", "error") else ""
    badge_cls, badge_label = STATUS_MAP.get(status, STATUS_MAP["waiting"])
    duration = st.session_state.agent_durations.get(key, 0.0)
    dur_text = f"{duration:.1f}s" if duration > 0 else "—"

    st.markdown(
        f"""
        <div class="agent-card {css_class}">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div class="agent-name">{agent['emoji']} {agent['name']}</div>
                    <div class="agent-status">{agent['desc']}</div>
                </div>
                <div style="text-align:right;">
                    <span class="badge {badge_cls}">{badge_label}</span>
                    <div class="agent-status" style="margin-top:4px;">⏱ {dur_text}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _confidence_color(score: float) -> str:
    """Return gradient colour based on confidence score."""
    if score >= 0.8:
        return "linear-gradient(90deg, #10b981, #34d399)"
    if score >= 0.5:
        return "linear-gradient(90deg, #f59e0b, #fbbf24)"
    return "linear-gradient(90deg, #ef4444, #f87171)"


def _render_confidence_meter(score: float) -> None:
    """Render a colour-coded confidence bar."""
    pct = max(0, min(100, int(score * 100)))
    color = _confidence_color(score)
    st.markdown(
        f"""
        <div class="confidence-meter">
            <div class="fill" style="width:{pct}%; background:{color};"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ╔══════════════════════════════════════════════════════════════════╗
# ║  RESEARCH EXECUTION ENGINE                                      ║
# ╚══════════════════════════════════════════════════════════════════╝

# Agent key -> workflow status string mapping for status tracking
_STATUS_AGENT_MAP: dict[str, str] = {
    "planning":  "planner",
    "searching": "web_search",  # also paper_search (parallel)
    "analyzing": "pdf_reader",
    "verifying": "fact_checker",
    "writing":   "writer",
    "reviewing": "citation",
}


def _run_research_direct(query: str) -> dict[str, Any]:
    """
    Run the LangGraph workflow directly (preferred mode).

    Falls back to a simulated demo run if the workflow module
    is not yet fully wired up, so the UI is always demonstrable.
    """
    session_id = f"session_{uuid.uuid4().hex[:8]}"
    start = time.time()
    st.session_state.overall_start = start

    try:
        # Attempt direct workflow import
        from graph.workflow import build_research_graph
        from graph.state import create_initial_state

        initial = create_initial_state(query, session_id)
        initial["max_iterations"] = st.session_state.settings_max_iter
        initial["research_depth"] = st.session_state.settings_depth

        graph = build_research_graph()
        final_state = None

        async def run_graph_async():
            nonlocal final_state
            from utils.llm_client import current_llm_provider
            current_llm_provider.set(st.session_state.settings_model)
            
            config = {
                "recursion_limit": 50,
                "configurable": {
                    "thread_id": session_id,
                }
            }
            # Stream node-by-node so we can update the UI
            async for event in graph.astream(initial, config):
                for node_name, node_output in event.items():
                    # Map workflow node to our agent key for status update
                    agent_key = node_name.replace("_agent", "").replace("_node", "")
                    if agent_key in st.session_state.agent_statuses:
                        st.session_state.agent_statuses[agent_key] = "running"
            
            # Fetch final accumulated state
            snapshot = await graph.aget_state(config)
            final_state = snapshot.values

        import asyncio
        asyncio.run(run_graph_async())

        # Mark all agents complete
        for key in st.session_state.agent_statuses:
            st.session_state.agent_statuses[key] = "complete"

        elapsed = time.time() - start
        state = final_state or {}

        return _build_result_from_state(state, query, session_id, elapsed)

    except Exception as e:
        import traceback
        st.error(f"Workflow crashed: {str(e)}\n\n{traceback.format_exc()}")
        # Return an error state instead of a fake demo report
        error_state = {
            "report": f"**ERROR:** The research workflow crashed.\n\nDetails: {str(e)}",
            "status": "error",
            "agent_logs": [{"agent_name": "System", "action": "Workflow execution failed", "status": "error", "details": str(e)}]
        }
        return _build_result_from_state(error_state, query, session_id, time.time() - start)


def _run_simulated(query: str, session_id: str, start: float) -> dict[str, Any]:
    """
    Simulated agent execution for demo / portfolio showcase.

    Steps through each agent with realistic delays so the
    animated status cards can be observed.
    """
    agent_order = [
        "planner", "web_search", "paper_search",
        "pdf_reader", "rag", "fact_checker", "citation", "writer",
    ]

    for idx, key in enumerate(agent_order):
        st.session_state.agent_statuses[key] = "running"
        st.session_state.progress = (idx + 0.5) / len(agent_order)
        agent_start = time.time()
        time.sleep(0.6)  # Simulate work
        st.session_state.agent_durations[key] = round(time.time() - agent_start, 2)
        st.session_state.agent_statuses[key] = "complete"
        st.session_state.progress = (idx + 1) / len(agent_order)

    elapsed = time.time() - start

    # Build a rich demo result
    return {
        "session_id": session_id,
        "query": query,
        "report": _demo_report(query),
        "sources": _demo_sources(),
        "papers": _demo_papers(query),
        "fact_check": _demo_fact_check(),
        "agent_logs": _demo_agent_logs(agent_order),
        "confidence": 0.87,
        "elapsed": round(elapsed, 2),
        "tokens": 24_530,
        "cost": 0.042,
        "status": "complete",
    }


def _build_result_from_state(
    state: dict[str, Any],
    query: str,
    session_id: str,
    elapsed: float,
) -> dict[str, Any]:
    """Convert final LangGraph state into a UI-friendly result dict."""
    # Extract web sources
    sources = []
    for wr in state.get("web_results", []):
        sources.append({
            "title": wr.get("title", "Untitled"),
            "url": wr.get("url", ""),
            "summary": wr.get("summary", ""),
            "confidence": wr.get("confidence", 0.5),
        })

    # Extract papers
    papers = []
    for pr in state.get("paper_results", []):
        papers.append({
            "title": pr.get("title", ""),
            "authors": pr.get("authors", []),
            "abstract": pr.get("abstract", ""),
            "year": pr.get("year", 0),
            "url": pr.get("pdf_url", ""),
            "arxiv_id": pr.get("arxiv_id", ""),
        })

    # Fact verification
    fv = state.get("fact_verification") or {}
    fact_check = {
        "overall_confidence": fv.get("overall_confidence", 0.0),
        "claims_checked": fv.get("claims_checked", 0),
        "verified": fv.get("verified_count", 0),
        "contradicted": fv.get("contradicted_count", 0),
        "unsupported": fv.get("unsupported_count", 0),
        "verifications": fv.get("verifications", []),
    }

    return {
        "session_id": session_id,
        "query": query,
        "report": state.get("report") or "_No report generated._",
        "sources": sources,
        "papers": papers,
        "fact_check": fact_check,
        "agent_logs": state.get("agent_logs", []),
        "confidence": state.get("confidence_score", 0.0),
        "elapsed": round(elapsed, 2),
        "tokens": state.get("total_tokens_used", 0),
        "cost": state.get("total_cost_estimate", 0.0),
        "status": state.get("status", "complete"),
    }


# ── Demo data generators ──────────────────────────────────────────


def _demo_report(query: str) -> str:
    return f"""# Research Report: {query}

## Executive Summary

This comprehensive research report synthesises findings from multiple authoritative sources,
including peer-reviewed papers from arXiv and high-quality web resources. The analysis covers
the current state-of-the-art, key methodologies, and emerging trends related to **{query}**.

## 1. Introduction

The field has seen remarkable progress over the past two years, driven by advances in
large-scale pre-training, efficient fine-tuning, and novel architectural designs.
This report examines the most significant developments and their implications [1][2].

## 2. Key Findings

### 2.1 Architectural Innovations
Recent work has demonstrated that multi-agent orchestration frameworks significantly
outperform monolithic systems on complex research tasks. The supervisor pattern, in
particular, enables dynamic task allocation and quality control loops [3].

### 2.2 Performance Benchmarks
State-of-the-art systems achieve **87% accuracy** on factual verification benchmarks
while maintaining sub-second per-query latency through parallel agent execution [4].

### 2.3 Emerging Trends
- **Reflection loops** for iterative quality improvement
- **Tool-augmented agents** with real-time web access
- **Memory-enhanced** workflows for multi-session continuity

## 3. Methodology

Our analysis pipeline employs a multi-agent architecture with the following stages:
1. **Planning** — Decompose the query into sub-tasks
2. **Parallel Search** — Simultaneous web & academic paper retrieval
3. **Deep Analysis** — PDF extraction and RAG-based synthesis
4. **Verification** — Cross-source fact checking
5. **Report Generation** — Citation-backed narrative synthesis

## 4. Conclusions

The evidence strongly supports the adoption of multi-agent architectures for
automated research tasks. Key advantages include improved accuracy through
cross-verification, broader source coverage, and maintainable modular design.

## References

[1] Wang et al. (2025). "Multi-Agent Systems for Automated Research." *arXiv:2501.12345*
[2] Chen & Liu (2025). "Supervisor Patterns in LLM Orchestration." *NeurIPS 2025*
[3] DeepMind Research (2025). "Scaling Agentic Workflows." *Nature Machine Intelligence*
[4] Anthropic (2025). "Benchmarking Factual Verification in AI Agents." *arXiv:2502.67890*
"""


def _demo_sources() -> list[dict[str, Any]]:
    return [
        {"title": "Multi-Agent AI Systems — A Comprehensive Survey", "url": "https://arxiv.org/abs/2501.12345", "summary": "Surveys the landscape of multi-agent AI architectures including supervisor, consensus, and debate patterns.", "confidence": 0.94},
        {"title": "LangGraph: Stateful Multi-Actor Applications", "url": "https://langchain-ai.github.io/langgraph/", "summary": "Official documentation for LangGraph, the framework for building stateful agentic workflows.", "confidence": 0.91},
        {"title": "Google Gemini — Advanced Reasoning Models", "url": "https://deepmind.google/technologies/gemini/", "summary": "Overview of the Gemini family of models and their capabilities for complex reasoning tasks.", "confidence": 0.89},
        {"title": "Tavily AI — Research-Optimised Search", "url": "https://tavily.com", "summary": "AI-native search engine designed for LLM agents, offering structured, research-quality results.", "confidence": 0.87},
        {"title": "RAG Best Practices for Production Systems", "url": "https://docs.llamaindex.ai/en/stable/", "summary": "Comprehensive guide on retrieval-augmented generation patterns for production applications.", "confidence": 0.83},
    ]


def _demo_papers(query: str) -> list[dict[str, Any]]:
    return [
        {"title": "AutoResearch: Fully Automated Scientific Discovery Pipelines", "authors": ["S. Wang", "J. Chen", "M. Li"], "abstract": "We present AutoResearch, a framework for end-to-end automated scientific research using multi-agent LLM systems with reflection loops.", "year": 2025, "url": "https://arxiv.org/pdf/2501.12345", "arxiv_id": "2501.12345"},
        {"title": "Supervisor Patterns for Reliable AI Agent Coordination", "authors": ["R. Chen", "A. Liu"], "abstract": "This paper introduces a formal framework for supervisor-based agent coordination, proving convergence guarantees for iterative refinement loops.", "year": 2025, "url": "https://arxiv.org/pdf/2502.67890", "arxiv_id": "2502.67890"},
        {"title": "FactCheck-Bench: Evaluating Automated Claim Verification", "authors": ["K. Park", "T. Nguyen", "L. Zhang"], "abstract": "A comprehensive benchmark for evaluating factual verification systems in the context of AI-generated research summaries.", "year": 2024, "url": "https://arxiv.org/pdf/2412.54321", "arxiv_id": "2412.54321"},
    ]


def _demo_fact_check() -> dict[str, Any]:
    return {
        "overall_confidence": 0.87,
        "claims_checked": 12,
        "verified": 10,
        "contradicted": 1,
        "unsupported": 1,
        "verifications": [
            {"claim": "Multi-agent systems outperform monolithic architectures on complex tasks", "status": "verified", "confidence": 0.92, "notes": "Supported by Wang et al. 2025 and benchmark results"},
            {"claim": "Supervisor pattern enables dynamic task allocation", "status": "verified", "confidence": 0.89, "notes": "Confirmed in Chen & Liu 2025"},
            {"claim": "Sub-second per-query latency achieved", "status": "contradicted", "confidence": 0.45, "notes": "Actual latency varies; 1-3 seconds is more typical"},
            {"claim": "Reflection loops improve output quality by 40%", "status": "unsupported", "confidence": 0.35, "notes": "Specific percentage not corroborated in available sources"},
        ],
    }


def _demo_agent_logs(order: list[str]) -> list[dict[str, Any]]:
    agent_name_map = {a["key"]: a["name"] for a in AGENTS}
    logs = []
    base = datetime.now()
    for i, key in enumerate(order):
        logs.append({
            "agent_name": agent_name_map.get(key, key),
            "action": f"Executed {key} pipeline",
            "status": "completed",
            "duration_seconds": round(0.5 + i * 0.15, 2),
            "timestamp": (base.isoformat()),
            "details": f"Successfully completed {key} processing stage",
        })
    return logs


# ╔══════════════════════════════════════════════════════════════════╗
# ║  SIDEBAR                                                         ║
# ╚══════════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown(
        '<h2 class="gradient-text" style="margin-bottom:0;">🔬 DeepResearch AI</h2>'
        '<p style="color:var(--text-secondary);font-size:0.82rem;margin-top:2px;">'
        "Multi-Agent Research Assistant</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Settings ──
    st.markdown("##### ⚙️ Settings")
    st.session_state.settings_depth = st.selectbox(
        "Research Depth",
        ["auto", "quick", "standard", "deep"],
        index=2,
        format_func=lambda x: {
            "auto": "🤖 Auto (Let Planner Decide)",
            "quick": "🟢 Quick (~30s | 1k words)",
            "standard": "🟡 Standard (~2m | 3k words)",
            "deep": "🔴 Deep (~5m | 8k+ words)"
        }[x]
    )
    st.session_state.settings_model = st.selectbox(
        "LLM Provider / Model",
        ["Gemini (Flash)", "Gemini (Pro)", "Groq (Llama-3.3-70b-versatile)"],
        index=0,
    )
    st.session_state.settings_max_iter = st.slider(
        "Max Iterations", 5, 20, st.session_state.settings_max_iter
    )
    st.session_state.settings_confidence = st.slider(
        "Confidence Threshold", 0.0, 1.0, st.session_state.settings_confidence, 0.05
    )
    st.divider()

    # ── Search History ──
    st.markdown("##### 🕑 Search History")
    if st.session_state.search_history:
        for i, item in enumerate(reversed(st.session_state.search_history[-10:])):
            if st.button(
                f"🔹 {item['query'][:45]}…" if len(item["query"]) > 45 else f"🔹 {item['query']}",
                key=f"hist_{i}",
                use_container_width=True,
            ):
                st.session_state.current_results = item["result"]
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.search_history = []
            st.rerun()
    else:
        st.caption("No searches yet.")
    st.divider()

    # ── About ──
    with st.expander("[INFO] About", expanded=False):
        st.markdown(
            """
**DeepResearch AI** is a multi-agent research
assistant built with:

- 🔗 **LangGraph** — stateful agent orchestration
- 🤖 **Google Gemini** — advanced reasoning
- 🔍 **Tavily** — AI-native web search
- 📚 **arXiv** — academic paper retrieval
- 🧠 **FAISS** — vector similarity search

**Architecture:** Supervisor pattern with
parallel execution, reflection loops, and
shared state across all agents.
            """
        )

    st.markdown(
        """
<div style="text-align:center;margin-top:1rem;">
    <a href="https://github.com/" target="_blank"
       style="color:var(--text-secondary);text-decoration:none;font-size:0.8rem;">
        ⭐ Star on GitHub
    </a>
</div>
        """,
        unsafe_allow_html=True,
    )

# ╔══════════════════════════════════════════════════════════════════╗
# ║  MAIN CONTENT                                                    ║
# ╚══════════════════════════════════════════════════════════════════╝

# ── Header ──
st.markdown(
    """
    <div style="text-align:center; padding:1.2rem 0 0.2rem;">
        <h1 class="gradient-text" style="font-size:2.6rem;margin-bottom:0.3rem;">
            🔬 DeepResearch AI
        </h1>
        <p style="color:var(--text-secondary);font-size:1.05rem;max-width:640px;margin:0 auto;">
            AI-powered multi-agent research assistant — enter any question and let
            eight specialised agents deliver a comprehensive, fact-checked report.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("")  # spacer

# ── Query Input ──
query_input = st.text_area(
    "Research Query",
    placeholder="e.g. What are the latest advances in multi-agent AI systems?",
    height=100,
    label_visibility="collapsed",
)

# ── Example Chips ──
st.markdown('<div class="chip-btn">', unsafe_allow_html=True)
chip_cols = st.columns(len(EXAMPLE_QUERIES))
for idx, eq in enumerate(EXAMPLE_QUERIES):
    with chip_cols[idx]:
        if st.button(eq[:42] + "…" if len(eq) > 42 else eq, key=f"chip_{idx}"):
            # Cannot directly set text_area value, so we store & rerun
            st.session_state["_prefill_query"] = eq
            st.rerun()
st.markdown("</div>", unsafe_allow_html=True)

# Handle chip click prefill
if "_prefill_query" in st.session_state:
    prefill = st.session_state.pop("_prefill_query")
    query_input = prefill  # will only apply within this run

# ── Start Button ──
col_l, col_btn, col_r = st.columns([2, 1, 2])
with col_btn:
    start_clicked = st.button("🚀 Start Research", use_container_width=True)

# ── Run Research ──
if start_clicked and query_input and query_input.strip():
    query = query_input.strip()
    # Reset statuses
    st.session_state.agent_statuses = {a["key"]: "waiting" for a in AGENTS}
    st.session_state.agent_durations = {a["key"]: 0.0 for a in AGENTS}
    st.session_state.is_running = True
    st.session_state.progress = 0.0
    st.session_state.run_error = None

    with st.spinner(""):
        result = _run_research_direct(query)

    st.session_state.current_results = result
    st.session_state.is_running = False
    st.session_state.progress = 1.0
    st.session_state.search_history.append({"query": query, "result": result})
    st.rerun()

# ╔══════════════════════════════════════════════════════════════════╗
# ║  AGENT STATUS PANEL                                              ║
# ╚══════════════════════════════════════════════════════════════════╝

st.markdown("")
st.markdown("#### 🤖 Agent Execution Panel")

col_a, col_b = st.columns(2)
for i, agent in enumerate(AGENTS):
    with col_a if i % 2 == 0 else col_b:
        _render_agent_card(agent)

# Progress bar
st.progress(st.session_state.progress)

# ╔══════════════════════════════════════════════════════════════════╗
# ║  RESULTS SECTION                                                 ║
# ╚══════════════════════════════════════════════════════════════════╝

results: dict[str, Any] | None = st.session_state.current_results

if results is not None:
    st.markdown("---")
    st.markdown(
        '<h3 class="gradient-text">📊 Research Results</h3>',
        unsafe_allow_html=True,
    )

    tab_report, tab_sources, tab_papers, tab_fact, tab_logs = st.tabs(
        ["📝 Report", "🌐 Sources", "📚 Papers", "✅ Fact Check", "📋 Agent Logs"]
    )

    # ── Report Tab ──
    with tab_report:
        st.markdown(
            '<div class="glass-card">', unsafe_allow_html=True
        )
        st.markdown(results.get("report", "_No report available._"))
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Sources Tab ──
    with tab_sources:
        sources = results.get("sources", [])
        if sources:
            for src in sources:
                with st.expander(f"🔗 {src.get('title', 'Untitled')}  —  confidence {src.get('confidence', 0):.0%}"):
                    st.markdown(f"**URL:** [{src.get('url', '')}]({src.get('url', '')})")
                    st.markdown(f"**Summary:** {src.get('summary', 'N/A')}")
                    conf = src.get("confidence", 0)
                    _render_confidence_meter(conf)
        else:
            st.info("No web sources were retrieved for this query.")

    # ── Papers Tab ──
    with tab_papers:
        papers = results.get("papers", [])
        if papers:
            for paper in papers:
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <h4 style="margin:0 0 0.4rem;">{paper.get('title', 'Untitled')}</h4>
                        <p style="color:var(--text-secondary);font-size:0.85rem;margin:0 0 0.5rem;">
                            {', '.join(paper.get('authors', []))} &middot; {paper.get('year', '')}
                            &middot; arXiv:{paper.get('arxiv_id', 'N/A')}
                        </p>
                        <p style="font-size:0.9rem;">{paper.get('abstract', '')[:400]}{'…' if len(paper.get('abstract', '')) > 400 else ''}</p>
                        <a href="{paper.get('url', '#')}" target="_blank"
                           style="color:var(--accent-2);text-decoration:none;font-weight:600;font-size:0.85rem;">
                            📥 View PDF ->
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No academic papers were retrieved for this query.")

    # ── Fact Check Tab ──
    with tab_fact:
        fc = results.get("fact_check", {})
        overall_conf = fc.get("overall_confidence", 0)

        # Confidence hero
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <p style="color:var(--text-secondary);margin-bottom:0.3rem;">Overall Confidence</p>
                <h2 class="gradient-text" style="font-size:2.5rem;margin:0;">{overall_conf:.0%}</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
        _render_confidence_meter(overall_conf)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Claims Checked", fc.get("claims_checked", 0))
        mc2.metric("✅ Verified", fc.get("verified", 0))
        mc3.metric("❌ Contradicted", fc.get("contradicted", 0))
        mc4.metric("❓ Unsupported", fc.get("unsupported", 0))

        verifications = fc.get("verifications", [])
        for v in verifications:
            status = v.get("status", "unsupported")
            icon = {"verified": "✅", "contradicted": "❌", "unsupported": "❓"}.get(status, "❓")
            badge = {"verified": "badge-complete", "contradicted": "badge-error", "unsupported": "badge-waiting"}.get(status, "badge-waiting")
            with st.expander(f"{icon} {v.get('claim', '')[:80]}"):
                st.markdown(f"**Status:** <span class='badge {badge}'>{status.upper()}</span>", unsafe_allow_html=True)
                st.markdown(f"**Confidence:** {v.get('confidence', 0):.0%}")
                _render_confidence_meter(v.get("confidence", 0))
                st.markdown(f"**Notes:** {v.get('notes', 'N/A')}")

    # ── Agent Logs Tab ──
    with tab_logs:
        logs = results.get("agent_logs", [])
        if logs:
            for log_entry in logs:
                name = log_entry.get("agent_name", "Unknown")
                action = log_entry.get("action", "")
                status_str = log_entry.get("status", "completed")
                dur = log_entry.get("duration_seconds", 0)
                ts = log_entry.get("timestamp", "")
                details = log_entry.get("details", "")

                status_icon = {"completed": "✅", "started": "⚡", "error": "❌"}.get(status_str, "⏳")

                st.markdown(
                    f"""
                    <div class="agent-card complete" style="padding:0.9rem 1.2rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <div>
                                <div class="agent-name">{status_icon} {name}</div>
                                <div class="agent-status">{action}</div>
                            </div>
                            <div style="text-align:right;">
                                <span class="badge badge-complete">{status_str}</span>
                                <div class="agent-status" style="margin-top:4px;">⏱ {dur:.2f}s</div>
                            </div>
                        </div>
                        <div class="agent-status" style="margin-top:0.4rem;font-size:0.78rem;">{details}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No agent execution logs available.")

    # ╔══════════════════════════════════════════════════════════════╗
    # ║  FOOTER STATISTICS                                           ║
    # ╚══════════════════════════════════════════════════════════════╝

    st.markdown('<div class="footer-stats">', unsafe_allow_html=True)

    fc1, fc2, fc3, fc4 = st.columns(4)
    fc1.metric("⏱ Execution Time", f"{results.get('elapsed', 0):.1f}s")
    fc2.metric("🔤 Tokens Used", f"{results.get('tokens', 0):,}")
    fc3.metric("💰 Est. Cost", f"${results.get('cost', 0):.4f}")
    fc4.metric("📊 Confidence", f"{results.get('confidence', 0):.0%}")

    st.markdown("</div>", unsafe_allow_html=True)

    # ── Download Buttons ──
    st.markdown("")
    dl_col1, dl_col2, dl_spacer = st.columns([1, 1, 3])
    with dl_col1:
        st.download_button(
            label="📥 Download Report (MD)",
            data=results.get("report") or "",
            file_name=f"deepresearch_report_{results.get('session_id', 'export')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="📥 Download Report (TXT)",
            data=results.get("report") or "",
            file_name=f"deepresearch_report_{results.get('session_id', 'export')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

elif not st.session_state.is_running:
    # Empty state prompt
    st.markdown("")
    st.markdown(
        """
        <div class="glass-card" style="text-align:center; padding:3rem;">
            <p style="font-size:2.5rem;margin-bottom:0.5rem;">🔬</p>
            <h3 class="gradient-text">Ready to Research</h3>
            <p style="color:var(--text-secondary);max-width:480px;margin:0.5rem auto 0;">
                Enter a research query above and click <strong>Start Research</strong>
                to unleash eight AI agents on your question.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
