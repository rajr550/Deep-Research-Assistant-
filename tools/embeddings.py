"""
Embedding Manager
=================
Sentence Transformers embedding utilities for text vectorization.
Uses a singleton pattern to avoid reloading the embedding model
across multiple calls.

Default model: 'all-MiniLM-L6-v2' (configurable via EMBEDDING_MODEL
environment variable).
"""

from __future__ import annotations

import threading
from typing import Optional

from sentence_transformers import SentenceTransformer

from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingManager:
    """
    Manages sentence-transformer embedding model with singleton pattern.

    The model is lazily loaded on first use and cached for subsequent calls.
    Thread-safe initialization ensures the model is only loaded once even
    under concurrent access.

    Attributes:
        model_name: Name of the sentence-transformers model to use.

    Example:
        >>> manager = EmbeddingManager()
        >>> vectors = manager.embed_texts(["Hello world", "Foo bar"])
        >>> assert len(vectors) == 2
        >>> assert len(vectors[0]) == 384  # all-MiniLM-L6-v2 dim
    """

    _instance: Optional[EmbeddingManager] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, model_name: str | None = None) -> EmbeddingManager:
        """
        Singleton factory - returns the existing instance if one exists.

        A new instance is only created on the first call. Subsequent calls
        return the cached instance regardless of the model_name argument.

        Args:
            model_name: Optional model name override. Only used on first
                        instantiation.
        """
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self, model_name: str | None = None) -> None:
        """
        Initialize the EmbeddingManager.

        The actual model loading is deferred until the first call to
        embed_texts or embed_query (lazy loading).

        Args:
            model_name: Name of the sentence-transformers model.
                        Defaults to the EMBEDDING_MODEL setting.
        """
        if self._initialized:
            return

        settings = get_settings()
        self.model_name: str = model_name or settings.EMBEDDING_MODEL
        self._model: Optional[SentenceTransformer] = None
        self._model_lock: threading.Lock = threading.Lock()
        self._initialized = True

        logger.info(
            f"EmbeddingManager initialized (model={self.model_name}, lazy load)"
        )

    def _get_model(self) -> SentenceTransformer:
        """
        Get or lazily load the sentence-transformer model.

        Thread-safe: uses a lock to ensure the model is loaded only once
        even if multiple threads call this concurrently.

        Returns:
            Loaded SentenceTransformer model instance.
        """
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(f"Loading embedding model: {self.model_name}")
                    self._model = SentenceTransformer(self.model_name)
                    logger.info(
                        f"Embedding model loaded: {self.model_name} "
                        f"(dim={self._model.get_sentence_embedding_dimension()})"
                    )
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of texts into dense vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors, where each vector is a list of floats.
            Returns an empty list if the input is empty.

        Raises:
            RuntimeError: If the model fails to load or encode.

        Example:
            >>> mgr = EmbeddingManager()
            >>> vecs = mgr.embed_texts(["machine learning", "deep learning"])
            >>> len(vecs)
            2
        """
        if not texts:
            logger.warning("embed_texts called with empty input")
            return []

        logger.debug(f"Embedding {len(texts)} texts")

        try:
            model = self._get_model()
            embeddings = model.encode(
                texts,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            result = [embedding.tolist() for embedding in embeddings]
            logger.debug(f"Successfully embedded {len(result)} texts")
            return result
        except Exception as exc:
            logger.error(f"Failed to embed texts: {exc}", exc_info=True)
            raise RuntimeError(f"Embedding failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query text into a dense vector.

        This is a convenience method for embedding a single query string.
        Functionally equivalent to embed_texts([query])[0].

        Args:
            query: The query text to embed.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            ValueError: If the query is empty.
            RuntimeError: If the model fails to load or encode.

        Example:
            >>> mgr = EmbeddingManager()
            >>> vec = mgr.embed_query("what is attention mechanism?")
            >>> len(vec)  # 384 for all-MiniLM-L6-v2
            384
        """
        if not query or not query.strip():
            raise ValueError("Query text cannot be empty")

        logger.debug(f"Embedding query: '{query[:80]}...'")

        try:
            model = self._get_model()
            embedding = model.encode(
                query,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return embedding.tolist()
        except Exception as exc:
            logger.error(f"Failed to embed query: {exc}", exc_info=True)
            raise RuntimeError(f"Query embedding failed: {exc}") from exc
