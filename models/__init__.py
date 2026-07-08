"""
Pydantic Models
===============
Structured data models for all agents and tools.
These models enforce type safety and provide clear contracts
between agents in the multi-agent workflow.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# 
# Planner Agent Models
# 

class ResearchTask(BaseModel):
    """A single sub-task in the research plan."""
    id: int = Field(description="Task sequence number")
    description: str = Field(description="What this task should accomplish")
    agent: str = Field(description="Which agent should handle this task")
    priority: str = Field(default="medium", description="high, medium, or low")
    depends_on: list[int] = Field(default_factory=list, description="Task IDs this depends on")


class ResearchPlan(BaseModel):
    """Structured research plan produced by the Planner Agent."""
    goal: str = Field(description="High-level research objective")
    methodology: str = Field(description="Research approach and strategy")
    assigned_depth: str = Field(default="standard", description="quick, standard, or deep")
    tasks: list[ResearchTask] = Field(description="Ordered list of research sub-tasks")
    required_sources: list[str] = Field(description="Types of sources needed: web, arxiv, papers")
    estimated_complexity: str = Field(default="medium", description="low, medium, or high")
    key_questions: list[str] = Field(default_factory=list, description="Key questions to answer")


# 
# Web Search Agent Models
# 

class WebSearchResult(BaseModel):
    """A single web search result."""
    title: str = Field(description="Page title")
    url: str = Field(description="Source URL")
    summary: str = Field(description="Content summary")
    raw_content: str = Field(default="", description="Full extracted content")
    confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="Relevance confidence")
    source_type: str = Field(default="web", description="Source category")
    retrieved_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class WebSearchOutput(BaseModel):
    """Aggregated output from the Web Search Agent."""
    query_used: str
    results: list[WebSearchResult]
    total_results: int
    search_time_seconds: float = 0.0


# 
# Research Paper Agent Models
# 

class PaperResult(BaseModel):
    """A single research paper from arXiv."""
    title: str = Field(description="Paper title")
    authors: list[str] = Field(description="List of author names")
    abstract: str = Field(description="Paper abstract")
    year: int = Field(description="Publication year")
    pdf_url: Optional[str] = Field(default=None, description="Direct PDF download URL")
    arxiv_id: str = Field(description="arXiv identifier")
    categories: list[str] = Field(default_factory=list, description="arXiv categories")
    published_date: str = Field(default="", description="Publication date")
    source: str = Field(default="arxiv")


class PaperSearchOutput(BaseModel):
    """Aggregated output from the Research Paper Agent."""
    query_used: str
    papers: list[PaperResult]
    total_found: int


# 
# PDF Analysis Agent Models
# 

class PDFSection(BaseModel):
    """An extracted section from a PDF document."""
    heading: str = Field(description="Section heading")
    content: str = Field(description="Section text content")
    page_numbers: list[int] = Field(default_factory=list)


class PDFExtraction(BaseModel):
    """Structured extraction from a PDF document."""
    paper_title: str = Field(description="Title of the paper")
    arxiv_id: str = Field(default="", description="arXiv ID if available")
    sections: list[PDFSection] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list, description="Main findings")
    figures_described: list[str] = Field(default_factory=list, description="Descriptions of figures")
    tables_described: list[str] = Field(default_factory=list, description="Descriptions of tables")
    equations: list[str] = Field(default_factory=list, description="Key equations found")
    methodology: str = Field(default="", description="Research methodology used")
    conclusions: str = Field(default="", description="Paper conclusions")
    total_pages: int = Field(default=0)


# 
# Fact Verification Agent Models
# 

class ClaimVerification(BaseModel):
    """Verification result for a single claim."""
    claim: str = Field(description="The claim being verified")
    status: str = Field(description="verified, contradicted, or unsupported")
    confidence: float = Field(ge=0.0, le=1.0, description="Verification confidence")
    supporting_sources: list[str] = Field(default_factory=list)
    contradicting_sources: list[str] = Field(default_factory=list)
    notes: str = Field(default="")


class FactVerificationOutput(BaseModel):
    """Full fact verification report."""
    claims_checked: int
    verified_count: int
    contradicted_count: int
    unsupported_count: int
    overall_confidence: float = Field(ge=0.0, le=1.0)
    verifications: list[ClaimVerification]
    agreements: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)


# 
# Citation Agent Models
# 

class Citation(BaseModel):
    """A properly formatted citation."""
    id: str = Field(description="Citation reference ID, e.g., [1]")
    authors: list[str] = Field(description="Author names")
    title: str = Field(description="Work title")
    year: int = Field(description="Publication year")
    source: str = Field(description="Journal, conference, or website")
    url: Optional[str] = Field(default=None, description="URL if available")
    doi: Optional[str] = Field(default=None, description="DOI if available")
    apa_format: str = Field(description="Full APA-formatted citation string")
    citation_type: str = Field(default="web", description="web, paper, book, etc.")


class CitationReport(BaseModel):
    """Citation analysis report."""
    citations: list[Citation]
    missing_citations: list[str] = Field(default_factory=list)
    total_citations: int = 0


# 
# Report Writer Agent Models
# 

class ReportSection(BaseModel):
    """A single section of the research report."""
    title: str
    content: str
    citations_used: list[str] = Field(default_factory=list)
    order: int = 0


class ResearchReport(BaseModel):
    """The final research report."""
    title: str
    executive_summary: str
    sections: list[ReportSection]
    references: list[str]
    methodology_note: str = ""
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    word_count: int = 0
    confidence_score: float = 0.0


# 
# Agent Logging Models
# 

class AgentLog(BaseModel):
    """Log entry for agent activity tracking."""
    agent_name: str
    action: str
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    duration_seconds: float = 0.0
    status: str = "started"  # started, completed, error
    details: str = ""
    tokens_used: int = 0
    cost_estimate: float = 0.0


# 
# API Models
# 

class ResearchRequest(BaseModel):
    """API request to start a research task."""
    query: str = Field(description="Research question or topic")
    depth: str = Field(default="auto", description="auto, quick, standard, or deep")
    max_iterations: int = Field(default=3, ge=1, le=10)
    include_papers: bool = Field(default=True)
    include_web: bool = Field(default=True)
    confidence_threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class ResearchResponse(BaseModel):
    """API response with research results."""
    session_id: str
    query: str
    report: str
    citations: list[Citation]
    confidence_score: float
    agents_used: list[str]
    total_sources: int
    execution_time_seconds: float
    tokens_used: int
    cost_estimate: float
    status: str


class AgentStatusUpdate(BaseModel):
    """Real-time status update for streaming."""
    agent_name: str
    status: str
    message: str
    progress: float = Field(ge=0.0, le=1.0)
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
