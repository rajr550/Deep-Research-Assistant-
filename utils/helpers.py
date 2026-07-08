"""
Helpers
=======
Shared utility functions used across agents and tools.
"""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime
from functools import wraps
from typing import Any, Callable

from tenacity import retry, stop_after_attempt, wait_exponential


def timed(func: Callable) -> Callable:
    """Decorator that measures and returns execution time."""
    @wraps(func)
    async def async_wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = await func(*args, **kwargs)
        duration = time.perf_counter() - start
        return result, duration

    @wraps(func)
    def sync_wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start
        return result, duration

    import asyncio
    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper


def generate_session_id() -> str:
    """Generate a unique session ID."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hash_part = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
    return f"session_{timestamp}_{hash_part}"


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text to max_length, adding ellipsis if needed."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text)
    # Remove special characters but keep punctuation
    text = re.sub(r"[^\w\s.,;:!?'\"-/()\[\]{}@#$%&*+=<>]", "", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """
    Split text into overlapping chunks for embedding.

    Args:
        text: Input text to chunk.
        chunk_size: Maximum characters per chunk.
        overlap: Number of overlapping characters between chunks.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        # Try to break at sentence boundary
        if end < len(text):
            last_period = text.rfind(".", start, end)
            if last_period > start + chunk_size // 2:
                end = last_period + 1
        chunks.append(text[start:end].strip())
        start = end - overlap

    return chunks


def estimate_tokens(text: str) -> int:
    """Rough estimation of token count (1 token  4 characters)."""
    return len(text) // 4


def estimate_cost(tokens: int, model: str = "gemini-2.5-flash") -> float:
    """
    Estimate API cost based on token usage.

    Prices are approximate and may change.
    """
    # Approximate pricing per 1M tokens
    pricing = {
        "gemini-2.5-flash": 0.15,  # $0.15 per 1M input tokens
        "gemini-2.5-pro": 1.25,
        "gemini-2.0-flash": 0.10,
    }
    price_per_token = pricing.get(model, 0.15) / 1_000_000
    return tokens * price_per_token


def format_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"
