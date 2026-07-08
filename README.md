# 🔬 DeepResearch AI — Multi-Agent Research Assistant

> **A production-quality multi-agent system that orchestrates eight specialised AI agents to deliver comprehensive, fact-checked research reports — powered by LangGraph, LangChain & Google Gemini.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.4%2B-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-2.5_Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge)](LICENSE)

---

## 🏗️ Architecture

DeepResearch AI uses a **Supervisor Pattern** — a central supervisor agent coordinates eight specialised agents that communicate through a shared LangGraph state. Agents can execute in parallel, go through reflection loops, and are dynamically routed based on task requirements.

```mermaid
graph TB
    User["🧑‍💻 User Query"] --> Supervisor["🎯 Supervisor<br/><i>Orchestration & Routing</i>"]

    Supervisor --> Planner["📋 Planner Agent<br/><i>Research Strategy</i>"]
    Planner --> Supervisor

    Supervisor --> |"Parallel Execution"| WebSearch["🌐 Web Search Agent<br/><i>Tavily API</i>"]
    Supervisor --> |"Parallel Execution"| PaperSearch["📄 Paper Search Agent<br/><i>arXiv API</i>"]

    WebSearch --> Supervisor
    PaperSearch --> Supervisor

    Supervisor --> PDFReader["📑 PDF Analysis Agent<br/><i>PyMuPDF</i>"]
    PDFReader --> Supervisor

    Supervisor --> RAG["🧠 RAG Agent<br/><i>FAISS + Embeddings</i>"]
    RAG --> Supervisor

    Supervisor --> FactChecker["✅ Fact Checker Agent<br/><i>Cross-Source Verification</i>"]
    FactChecker --> Supervisor

    Supervisor --> CitationAgent["📚 Citation Agent<br/><i>APA Formatting</i>"]
    CitationAgent --> Supervisor

    Supervisor --> Writer["✍️ Report Writer Agent<br/><i>Synthesis & Narrative</i>"]
    Writer --> Supervisor

    Supervisor --> |"Reflection Loop"| QualityCheck{"🔄 Quality<br/>Sufficient?"}
    QualityCheck --> |"No"| Supervisor
    QualityCheck --> |"Yes"| FinalReport["📊 Final Research Report"]

    style Supervisor fill:#7c3aed,stroke:#6d28d9,color:#fff
    style FinalReport fill:#10b981,stroke:#059669,color:#fff
    style QualityCheck fill:#f59e0b,stroke:#d97706,color:#fff
    style User fill:#06b6d4,stroke:#0891b2,color:#fff
```

---

## 🤖 Agent Responsibilities

| Agent | Emoji | Role | Key Inputs | Key Outputs |
|-------|-------|------|------------|-------------|
| **Planner Agent** | 📋 | Decomposes the user query into a structured research plan with sub-tasks, priorities, and dependencies | User query | `ResearchPlan` with tasks, methodology, key questions |
| **Web Search Agent** | 🌐 | Searches the web for relevant sources using Tavily's AI-optimised search | Research plan & query | `WebSearchOutput` — ranked results with confidence scores |
| **Paper Search Agent** | 📄 | Retrieves academic papers from arXiv matching the research topic | Research plan & query | `PaperSearchOutput` — papers with titles, authors, abstracts |
| **PDF Analysis Agent** | 📑 | Extracts structured information from retrieved PDF papers | Paper PDF URLs | `PDFExtraction` — sections, key findings, methodology |
| **RAG Agent** | 🧠 | Indexes all retrieved content into a FAISS vector store and retrieves the most relevant context chunks | Web results, paper extractions | Ranked context chunks for synthesis |
| **Fact Checker Agent** | ✅ | Cross-references claims across multiple sources to verify factual accuracy | Draft report, all sources | `FactVerificationOutput` — claim-by-claim verdicts |
| **Citation Agent** | 📚 | Generates properly formatted APA citations and maps them to in-text references | All sources & papers | `CitationReport` with formatted references |
| **Report Writer Agent** | ✍️ | Synthesises all findings into a comprehensive, well-structured research report | Verified facts, RAG context, citations | `ResearchReport` — final markdown report |

---

## 🔄 LangGraph Workflow

The workflow is implemented as a **LangGraph StateGraph** with conditional edges, parallel branches, and a reflection loop:

```mermaid
stateDiagram-v2
    [*] --> Planning : User submits query

    Planning --> ParallelSearch : Plan created

    state ParallelSearch {
        [*] --> WebSearch
        [*] --> PaperSearch
        WebSearch --> [*]
        PaperSearch --> [*]
    }

    ParallelSearch --> PDFAnalysis : Results gathered
    PDFAnalysis --> RAGIndexing : PDFs extracted
    RAGIndexing --> Synthesis : Context indexed
    Synthesis --> FactCheck : Draft report
    FactCheck --> QualityGate : Verification done

    state QualityGate <<choice>>
    QualityGate --> ReflectionLoop : Confidence < threshold
    QualityGate --> CitationFormat : Confidence ≥ threshold

    ReflectionLoop --> ParallelSearch : Re-search with refined queries

    CitationFormat --> FinalReport : Citations attached
    FinalReport --> [*] : ✅ Complete
```

### Key Workflow Features

| Feature | Description |
|---------|-------------|
| **Parallel Execution** | Web search and paper search run simultaneously via LangGraph's `Send()` API, reducing total execution time |
| **Reflection Loop** | If the fact-checker's confidence score falls below the configured threshold, the workflow loops back for additional research with refined queries |
| **Conditional Routing** | The supervisor dynamically selects the next agent based on current state — skip PDF analysis if no papers found, skip RAG if context is sufficient |
| **Shared State** | All agents read from and write to a single `ResearchState` TypedDict using annotated reducers (`operator.add`, `merge_dicts`) for safe concurrent updates |
| **Memory & Checkpointing** | LangGraph's built-in checkpointing enables session persistence, allowing users to resume or extend previous research sessions |

---

## ✨ Features

- 🔬 **Eight Specialised AI Agents** — each with distinct responsibilities and tools
- ⚡ **Parallel Execution** — web and paper searches run concurrently
- 🔄 **Reflection Loops** — iterative quality improvement until confidence threshold is met
- 🎯 **Supervisor Pattern** — intelligent routing and coordination of agents
- ✅ **Fact Verification** — cross-source claim checking with confidence scores
- 📚 **Auto-Citations** — APA-formatted references with in-text mapping
- 🧠 **RAG Pipeline** — FAISS vector store with sentence-transformer embeddings
- 📄 **PDF Analysis** — automated extraction of key findings from academic papers
- 🌐 **AI-Powered Web Search** — Tavily integration for research-quality results
- 🖥️ **Stunning Streamlit UI** — dark-themed glassmorphism interface with animated agent cards
- 🔌 **FastAPI Backend** — REST API for programmatic access
- 📊 **Execution Observability** — per-agent timing, token usage, cost estimates
- 📥 **Report Export** — download final reports as Markdown
- 🔧 **Configurable** — adjustable models, iterations, confidence thresholds

---

## 📁 Project Structure

```
research-assistant/
├── 📄 __init__.py              # Package metadata (version, author)
├── 📄 .env.example             # Environment variable template
├── 📄 .env                     # Your local API keys (git-ignored)
├── 📄 requirements.txt         # Python dependencies
├── 📄 README.md                # This file
│
├── 🤖 agents/                  # Specialised AI agents
│   ├── __init__.py             # Agent registry & exports
│   ├── planner.py              # Research planning agent
│   ├── search.py               # Web search agent (Tavily)
│   ├── paper.py                # arXiv paper search agent
│   ├── pdf_reader.py           # PDF extraction agent (PyMuPDF)
│   ├── rag.py                  # RAG indexing & retrieval agent
│   ├── fact_checker.py         # Fact verification agent
│   ├── citation.py             # Citation formatting agent
│   └── writer.py               # Report synthesis agent
│
├── 🔗 graph/                   # LangGraph workflow
│   ├── __init__.py
│   ├── state.py                # ResearchState definition & reducers
│   └── workflow.py             # StateGraph construction & compilation
│
├── 🧰 tools/                   # Agent tool implementations
│   └── __init__.py
│
├── 📦 models/                  # Pydantic data models
│   └── __init__.py             # All models (20+ classes)
│
├── 🌐 api/                     # FastAPI REST backend
│   └── __init__.py
│
├── 🖥️ ui/                      # Streamlit frontend
│   ├── __init__.py
│   └── streamlit_app.py        # Production-quality dark UI
│
├── 🛠️ utils/                   # Shared utilities
│   ├── __init__.py
│   ├── config.py               # Settings & env management
│   ├── helpers.py              # Common helper functions
│   ├── llm_client.py           # Gemini LLM client wrapper
│   └── logger.py               # Structured logging setup
│
└── 🧪 tests/                   # Test suite
    └── __init__.py
```

---

## 🚀 Installation

### Prerequisites

- **Python 3.11+**
- **Google Gemini API key** — [Get one free](https://aistudio.google.com/)
- **Tavily API key** — [Sign up](https://tavily.com/)

### Step-by-Step Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-username/deepresearch-ai.git
cd deepresearch-ai/research-assistant

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env with your API keys:
#   GEMINI_API_KEY=your-key-here
#   TAVILY_API_KEY=your-key-here

# 5. Launch the Streamlit UI
streamlit run ui/streamlit_app.py
```

### (Optional) Run the FastAPI Backend

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🖥️ Screenshots

> _Screenshots of the running application will be added here._

| View | Description |
|------|-------------|
| **Landing Page** | Dark-themed hero with query input and example chips |
| **Agent Execution** | Animated glowing agent cards with real-time status |
| **Research Report** | Rendered markdown with inline citations |
| **Fact Check Panel** | Confidence meter and claim-by-claim verification |
| **Papers View** | Glassmorphism cards with paper metadata and PDF links |

---

## 📊 Example Outputs

### Example Query

> **"What are the latest advances in multi-agent AI systems?"**

### Sample Results Summary

| Metric | Value |
|--------|-------|
| Execution Time | ~8.2 seconds |
| Sources Retrieved | 12 web + 5 arXiv papers |
| Claims Verified | 15 / 17 (88%) |
| Overall Confidence | 87% |
| Report Length | ~2,400 words |
| Citations Generated | 9 APA-formatted references |

### Sample Report Outline

```
1. Executive Summary
2. Introduction — Current State of Multi-Agent AI
3. Key Findings
   3.1 Architectural Innovations (Supervisor, Debate, Consensus)
   3.2 Performance Benchmarks
   3.3 Emerging Trends (Reflection, Tool-use, Memory)
4. Methodology
5. Conclusions & Future Directions
6. References [1]-[9]
```

---

## 🔧 Configuration

All settings are managed via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `TAVILY_API_KEY` | *(required)* | Tavily search API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model variant |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for RAG embeddings |
| `MAX_SEARCH_RESULTS` | `10` | Maximum web search results per query |
| `MAX_PAPERS` | `5` | Maximum arXiv papers to retrieve |
| `MAX_ITERATIONS` | `3` | Maximum reflection loop iterations |
| `CONFIDENCE_THRESHOLD` | `0.7` | Minimum confidence to skip reflection |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## 🐳 Docker

### Build & Run

```bash
# Build the image
docker build -t deepresearch-ai .

# Run the container
docker run -p 8501:8501 -p 8000:8000 \
  -e GEMINI_API_KEY=your-key \
  -e TAVILY_API_KEY=your-key \
  deepresearch-ai
```

### Docker Compose

```yaml
version: "3.9"
services:
  deepresearch:
    build: .
    ports:
      - "8501:8501"   # Streamlit
      - "8000:8000"   # FastAPI
    env_file:
      - .env
    volumes:
      - ./data:/app/data
    restart: unless-stopped
```

```bash
docker-compose up -d
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=. --cov-report=html

# Run a specific test module
pytest tests/test_agents.py -v
```

---

## 🗺️ Future Improvements

- 🖼️ **Multi-Modal Support** — analyse images, charts, and diagrams within papers
- 🔬 **Semantic Scholar Integration** — broader academic paper coverage beyond arXiv
- 💾 **Agent Memory Across Sessions** — persistent memory for follow-up research
- 🧠 **Custom Fine-Tuned Models** — domain-specific models for improved accuracy
- 🌐 **Web UI Alternative** — React/Next.js frontend as an alternative to Streamlit
- 📡 **WebSocket Streaming** — real-time agent status via WebSocket instead of polling
- 🗂️ **Research Library** — saved research history with search and organisation
- 🔗 **Citation Graph Visualisation** — interactive graph of source relationships
- 📱 **Mobile-Responsive Design** — optimised UI for tablet and mobile devices

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **[LangGraph](https://langchain-ai.github.io/langgraph/)** & **[LangChain](https://langchain.com/)** — agent orchestration and LLM framework
- **[Google Gemini](https://deepmind.google/technologies/gemini/)** — advanced reasoning and generation
- **[Tavily](https://tavily.com/)** — AI-native search engine for agents
- **[arXiv](https://arxiv.org/)** — open-access academic paper repository
- **[FAISS](https://github.com/facebookresearch/faiss)** — efficient similarity search
- **[Streamlit](https://streamlit.io/)** — rapid UI development
- **[IIT Bombay Analytics Club](https://www.analyticsclub.iitb.ac.in/)** — Agentic AI LS'26 programme

---

<div align="center">
    <b>Built with ❤️ for the Agentic AI LS'26 Capstone Project</b>
    <br/>
    <sub>⭐ Star this repo if you found it helpful!</sub>
</div>
