"""
RAG Agent
=========
Retrieval-Augmented Generation agent that collects all gathered text from
web results, paper abstracts, and PDF extractions, chunks it, indexes it
into a FAISS vector store, and retrieves the most relevant passages for
the user's research query.

This agent bridges the information-gathering phase and the synthesis
phase, ensuring the writer and fact-checker have focused, relevant
context rather than raw bulk data.
"""

from __future__ import annotations

import time
from typing import Any

from graph.state import ResearchState
from tools.vectorstore import index_documents, query_vectorstore
from utils.config import get_settings
from utils.helpers import chunk_text, clean_text, truncate_text
from utils.logger import get_logger, log_agent_activity

logger = get_logger(__name__)

# Number of top-k chunks to retrieve per query
_DEFAULT_TOP_K = 10


class RAGAgent:
    """
    Retrieval-Augmented Generation Agent.

    Responsibilities
    ----------------
    * Collect all text gathered by upstream agents (web, papers, PDFs).
    * Chunk the text with overlap for embedding quality.
    * Index chunks into the FAISS vector store via ``tools.vectorstore``.
    * Query the vector store with the research query and key questions.
    * Return the most relevant context passages.

    State Updates
    -------------
    * ``rag_context``       - list of relevant text passages.
    * ``documents_indexed`` - total number of chunks indexed.
    * ``agent_logs``        - observability log entries.
    """

    def __init__(self) -> None:
        self.agent_name: str = "rag"
        self.settings = get_settings()

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #
    async def run(self, state: ResearchState) -> dict[str, Any]:
        """
        Index all gathered content and retrieve relevant context.

        Parameters
        ----------
        state : ResearchState
            Must contain at least some of ``web_results``,
            ``paper_results``, and ``pdf_extractions``.

        Returns
        -------
        dict
            State update with ``rag_context``, ``documents_indexed``,
            and ``agent_logs``.
        """
        start = time.perf_counter()
        logs: list[dict] = []
        errors: list[str] = []

        logs.append(
            log_agent_activity(
                self.agent_name,
                action="Starting RAG indexing and retrieval",
                status="started",
            )
        )

        try:
            # ---- 1. Collect texts and metadata ---- #
            texts, metadatas = self._collect_documents(state)

            if not texts:
                duration = time.perf_counter() - start
                logs.append(
                    log_agent_activity(
                        self.agent_name,
                        action="No documents to index",
                        status="completed",
                        details="No text content found from upstream agents",
                        duration=duration,
                    )
                )
                return {
                    "rag_context": [],
                    "documents_indexed": 0,
                    "agent_logs": logs,
                }

            # ---- 2. Chunk texts ---- #
            all_chunks: list[str] = []
            all_chunk_meta: list[dict] = []

            for text, meta in zip(texts, metadatas):
                chunks = chunk_text(text, chunk_size=1000, overlap=200)
                for chunk in chunks:
                    if chunk.strip():
                        all_chunks.append(chunk)
                        all_chunk_meta.append(meta)

            logger.info(
                f"RAGAgent: {len(texts)} documents -> {len(all_chunks)} chunks"
            )

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="Document chunking complete",
                    status="info",
                    details=(
                        f"{len(texts)} documents chunked into "
                        f"{len(all_chunks)} segments"
                    ),
                )
            )

            # ---- 3. Index into vector store ---- #
            index_documents(all_chunks, all_chunk_meta)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="FAISS indexing complete",
                    status="info",
                    details=f"{len(all_chunks)} chunks indexed",
                )
            )

            # ---- 4. Retrieve relevant context ---- #
            queries = self._build_retrieval_queries(state)
            rag_context: list[str] = []
            seen_chunks: set[str] = set()

            for query in queries:
                results = query_vectorstore(query, k=_DEFAULT_TOP_K)
                for result in results:
                    # result may be a string or a dict with 'content'
                    content = (
                        result if isinstance(result, str)
                        else result.get("content", result.get("page_content", str(result)))
                    )
                    # Deduplicate by content hash
                    content_key = content[:200]
                    if content_key not in seen_chunks:
                        seen_chunks.add(content_key)
                        rag_context.append(content)

            duration = time.perf_counter() - start
            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="RAG retrieval completed",
                    status="completed",
                    details=(
                        f"Retrieved {len(rag_context)} unique passages "
                        f"from {len(all_chunks)} indexed chunks"
                    ),
                    duration=duration,
                )
            )

            result_dict: dict[str, Any] = {
                "rag_context": rag_context,
                "documents_indexed": len(all_chunks),
                "agent_logs": logs,
            }
            if errors:
                result_dict["errors"] = errors
            return result_dict

        except Exception as exc:
            duration = time.perf_counter() - start
            error_msg = f"RAGAgent failed: {exc}"
            logger.error(error_msg)

            logs.append(
                log_agent_activity(
                    self.agent_name,
                    action="RAG processing failed",
                    status="error",
                    details=str(exc),
                    duration=duration,
                )
            )
            return {
                "rag_context": [],
                "documents_indexed": 0,
                "agent_logs": logs,
                "errors": [error_msg],
            }

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #
    def _collect_documents(
        self, state: ResearchState
    ) -> tuple[list[str], list[dict]]:
        """
        Gather all text content and associated metadata from the state.

        Pulls from ``web_results``, ``paper_results``, and
        ``pdf_extractions``.
        """
        texts: list[str] = []
        metadatas: list[dict] = []

        # ---- Web results ---- #
        for wr in state.get("web_results", []) or []:
            content = wr.get("raw_content") or wr.get("summary", "")
            content = clean_text(content)
            if content:
                texts.append(content)
                metadatas.append({
                    "source": wr.get("url", ""),
                    "title": wr.get("title", ""),
                    "type": "web",
                })

        # ---- Paper abstracts ---- #
        for pr in state.get("paper_results", []) or []:
            abstract = clean_text(pr.get("abstract", ""))
            if abstract:
                texts.append(
                    f"Title: {pr.get('title', '')}\n"
                    f"Authors: {', '.join(pr.get('authors', []))}\n"
                    f"Abstract: {abstract}"
                )
                metadatas.append({
                    "source": pr.get("pdf_url", pr.get("arxiv_id", "")),
                    "title": pr.get("title", ""),
                    "type": "paper",
                    "arxiv_id": pr.get("arxiv_id", ""),
                })

        # ---- PDF extractions ---- #
        for pdf in state.get("pdf_extractions", []) or []:
            parts: list[str] = []

            # Sections
            for section in pdf.get("sections", []):
                heading = section.get("heading", "")
                content = section.get("content", "")
                if content:
                    parts.append(f"## {heading}\n{content}" if heading else content)

            # Key findings
            findings = pdf.get("key_findings", [])
            if findings:
                parts.append("Key Findings:\n" + "\n".join(f"- {f}" for f in findings))

            # Methodology & conclusions
            if pdf.get("methodology"):
                parts.append(f"Methodology: {pdf['methodology']}")
            if pdf.get("conclusions"):
                parts.append(f"Conclusions: {pdf['conclusions']}")

            full_text = clean_text("\n\n".join(parts))
            if full_text:
                texts.append(full_text)
                metadatas.append({
                    "source": pdf.get("arxiv_id", ""),
                    "title": pdf.get("paper_title", ""),
                    "type": "pdf_extraction",
                })

        return texts, metadatas

    def _build_retrieval_queries(self, state: ResearchState) -> list[str]:
        """Build a set of queries for vector store retrieval."""
        queries: list[str] = [state["query"]]
        plan = state.get("research_plan", {}) or {}

        for question in plan.get("key_questions", [])[:3]:
            if question not in queries:
                queries.append(question)

        return queries
