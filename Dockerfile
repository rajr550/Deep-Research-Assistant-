# ============================================================
# Multi-Agent AI Research Assistant — Dockerfile
# ============================================================
# Multi-stage build for production deployment.
# Runs both FastAPI (port 8000) and Streamlit (port 8501).
# ============================================================

# ── Stage 1: Builder ──────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build-time system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: Runtime ─────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Labels
LABEL maintainer="research-assistant"
LABEL description="Multi-Agent AI Research Assistant"

# Install runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd --gid 1000 appuser \
    && useradd --uid 1000 --gid appuser --shell /bin/bash --create-home appuser

WORKDIR /app

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

# Copy application source code
COPY . .

# Create data directories
RUN mkdir -p data/vectorstore data/pdfs data/reports \
    && chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose ports: FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Health check for FastAPI
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start both FastAPI and Streamlit
# Uses shell form to support running two processes
CMD uvicorn api.main:app --host 0.0.0.0 --port 8000 & \
    streamlit run ui/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true & \
    wait
