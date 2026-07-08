"""
Configuration
=============
Centralized configuration management using Pydantic Settings.
Loads environment variables from .env file with validation.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load .env file from project root
_project_root = Path(__file__).parent.parent
load_dotenv(_project_root / ".env")


class Settings:
    """Application settings loaded from environment variables."""

    def __init__(self) -> None:
        # ===== API Keys =====
        self.GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
        self.TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")
        self.GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

        # ===== Model Configuration =====
        self.GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

        # ===== Application Settings =====
        self.MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
        self.MAX_PAPERS: int = int(os.getenv("MAX_PAPERS", "5"))
        self.MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "3"))
        self.CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))
        self.LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

        # ===== Paths =====
        self.PROJECT_ROOT: Path = _project_root
        self.DATA_DIR: Path = _project_root / "data"
        self.VECTORSTORE_DIR: Path = _project_root / "data" / "vectorstore"
        self.PDF_CACHE_DIR: Path = _project_root / "data" / "pdfs"
        self.REPORTS_DIR: Path = _project_root / "data" / "reports"

        # Ensure directories exist
        for d in [self.DATA_DIR, self.VECTORSTORE_DIR, self.PDF_CACHE_DIR, self.REPORTS_DIR]:
            d.mkdir(parents=True, exist_ok=True)

    def validate(self) -> list[str]:
        """Validate required settings and return list of issues."""
        issues = []
        if not self.GEMINI_API_KEY or self.GEMINI_API_KEY.startswith("your-"):
            if not self.GROQ_API_KEY or self.GROQ_API_KEY.startswith("your-"):
                issues.append("Neither GEMINI_API_KEY nor GROQ_API_KEY is set. Please set at least one.")
        if not self.TAVILY_API_KEY or self.TAVILY_API_KEY.startswith("your-"):
            issues.append("TAVILY_API_KEY is not set. Get one at https://tavily.com/")
        return issues


@lru_cache()
def get_settings() -> Settings:
    """Get cached application settings singleton."""
    return Settings()
