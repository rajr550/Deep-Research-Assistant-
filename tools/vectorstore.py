"""
Vector Store Manager
====================
FAISS-based vector store for document indexing and similarity search.
Provides both a class-based interface (VectorStoreManager) and module-level
convenience functions for quick access via a singleton instance.

Integrates with the EmbeddingManager for text vectorization and supports
persistence to disk via FAISS serialization.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None  # type: ignore[assignment]

from tools.embeddings import EmbeddingManager
from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)

# Constants
_INDEX_FILENAME = "faiss_index.bin"
_METADATA_FILENAME = "metadata.json"


class VectorStoreManager:
    """
    FAISS vector store for document indexing and similarity search.

    Manages a FAISS index and associated metadata, providing methods
    for indexing documents, querying for similar content, and persisting
    the index to disk.

    Attributes:
        persist_dir: Directory for saving/loading the FAISS index.

    Example:
        >>> vsm = VectorStoreManager()
        >>> count = vsm.index_documents(
        ...     ["Machine learning overview", "Deep learning basics"],
        ...     metadatas=[{"source": "web"}, {"source": "paper"}],
        ... )
        >>> results = vsm.query("what is deep learning?", k=1)
        >>> print(results[0]["text"])
    """

    def __init__(self, persist_dir: str | None = None) -> None:
        """
        Initialize the VectorStoreManager.

        Args:
            persist_dir: Directory path for persisting the FAISS index.
                         Defaults to the VECTORSTORE_DIR from settings.
        """
        if faiss is None:
            raise ImportError(
                "faiss-cpu is required for VectorStoreManager. "
                "Install it with: pip install faiss-cpu"
            )

        settings = get_settings()
        self.persist_dir: Path = Path(persist_dir or str(settings.VECTORSTORE_DIR))
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._embedding_manager: EmbeddingManager = EmbeddingManager()
        self._index: Optional[faiss.Index] = None
        self._texts: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._dimension: int | None = None
        self._lock: threading.Lock = threading.Lock()

        logger.info(f"VectorStoreManager initialized (persist_dir={self.persist_dir})")

    def _ensure_index(self, dimension: int) -> None:
        """
        Ensure the FAISS index is initialized with the correct dimension.

        Creates a new IndexFlatL2 if one does not exist or if the dimension
        has changed.

        Args:
            dimension: Embedding vector dimension.
        """
        if self._index is None or self._dimension != dimension:
            self._index = faiss.IndexFlatL2(dimension)
            self._dimension = dimension
            logger.debug(f"FAISS index created with dimension {dimension}")

    def index_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> int:
        """
        Index a batch of text documents into the vector store.

        Each text is embedded and added to the FAISS index along with
        its optional metadata.

        Args:
            texts: List of text strings to index.
            metadatas: Optional list of metadata dicts, one per text.
                       If None, empty dicts are used.

        Returns:
            Total number of documents in the index after insertion.

        Raises:
            ValueError: If texts and metadatas have different lengths.
            RuntimeError: If embedding or indexing fails.

        Example:
            >>> vsm = VectorStoreManager()
            >>> count = vsm.index_documents(
            ...     ["text1", "text2"],
            ...     metadatas=[{"source": "web"}, {"source": "arxiv"}],
            ... )
        """
        if not texts:
            logger.warning("index_documents called with empty texts list")
            return len(self._texts)

        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError(
                f"texts ({len(texts)}) and metadatas ({len(metadatas)}) "
                f"must have the same length"
            )

        if metadatas is None:
            metadatas = [{} for _ in texts]

        logger.info(f"Indexing {len(texts)} documents into vector store")

        try:
            # Embed all texts
            embeddings = self._embedding_manager.embed_texts(texts)
            if not embeddings:
                logger.warning("No embeddings returned for the provided texts")
                return len(self._texts)

            vectors = np.array(embeddings, dtype=np.float32)
            dimension = vectors.shape[1]

            with self._lock:
                self._ensure_index(dimension)
                assert self._index is not None  # for type checker

                # Add vectors to FAISS index
                self._index.add(vectors)

                # Store texts and metadata
                self._texts.extend(texts)
                self._metadatas.extend(metadatas)

            total = len(self._texts)
            logger.info(
                f"Indexed {len(texts)} documents. Total in store: {total}"
            )
            return total

        except Exception as exc:
            logger.error(f"Failed to index documents: {exc}", exc_info=True)
            raise RuntimeError(f"Document indexing failed: {exc}") from exc

    def query(
        self,
        query: str,
        k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Query the vector store for the most similar documents.

        Embeds the query text and performs a FAISS similarity search to
        find the k nearest documents.

        Args:
            query: The query text to search for.
            k: Number of top results to return (default: 5).

        Returns:
            List of dicts, each containing:
                - text (str): The matched document text.
                - metadata (dict): Associated metadata.
                - score (float): L2 distance score (lower is more similar).
                - rank (int): Result rank (1-indexed).

            Returns an empty list if the store is empty.

        Example:
            >>> vsm = VectorStoreManager()
            >>> results = vsm.query("attention mechanism", k=3)
            >>> for r in results:
            ...     print(f"[{r['rank']}] score={r['score']:.4f}: {r['text'][:50]}")
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Query on empty vector store - returning empty results")
            return []

        logger.debug(f"Querying vector store: '{query[:80]}...', k={k}")

        try:
            # Embed the query
            query_vector = self._embedding_manager.embed_query(query)
            query_array = np.array([query_vector], dtype=np.float32)

            # Clamp k to the number of indexed documents
            effective_k = min(k, self._index.ntotal)

            # Search
            distances, indices = self._index.search(query_array, effective_k)

            results: list[dict[str, Any]] = []
            for rank, (idx, dist) in enumerate(
                zip(indices[0], distances[0]), start=1
            ):
                if idx < 0 or idx >= len(self._texts):
                    continue

                results.append({
                    "text": self._texts[idx],
                    "metadata": self._metadatas[idx],
                    "score": float(dist),
                    "rank": rank,
                })

            logger.debug(f"Query returned {len(results)} results")
            return results

        except Exception as exc:
            logger.error(f"Vector store query failed: {exc}", exc_info=True)
            return []

    def clear(self) -> None:
        """
        Clear all documents from the vector store.

        Resets the FAISS index, texts, and metadata to empty state.
        Does NOT remove persisted files from disk - call save() after
        clear() to overwrite the persisted state.
        """
        with self._lock:
            self._index = None
            self._texts.clear()
            self._metadatas.clear()
            self._dimension = None

        logger.info("Vector store cleared")

    def save(self) -> None:
        """
        Persist the FAISS index and metadata to disk.

        Saves:
            - FAISS index binary to ``persist_dir/faiss_index.bin``
            - Texts and metadata JSON to ``persist_dir/metadata.json``

        Raises:
            RuntimeError: If saving fails.
        """
        if self._index is None or self._index.ntotal == 0:
            logger.warning("Nothing to save - vector store is empty")
            return

        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)

            # Save FAISS index
            index_path = str(self.persist_dir / _INDEX_FILENAME)
            faiss.write_index(self._index, index_path)

            # Save metadata
            metadata_path = self.persist_dir / _METADATA_FILENAME
            metadata_payload = {
                "texts": self._texts,
                "metadatas": self._metadatas,
                "dimension": self._dimension,
            }
            metadata_path.write_text(
                json.dumps(metadata_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            logger.info(
                f"Vector store saved to {self.persist_dir} "
                f"({self._index.ntotal} vectors)"
            )

        except Exception as exc:
            logger.error(f"Failed to save vector store: {exc}", exc_info=True)
            raise RuntimeError(f"Vector store save failed: {exc}") from exc

    def load(self) -> None:
        """
        Load a previously persisted FAISS index and metadata from disk.

        Reads from the persist_dir specified at initialization.
        Silently returns if no persisted data is found.

        Raises:
            RuntimeError: If loading fails due to corrupted data.
        """
        index_path = self.persist_dir / _INDEX_FILENAME
        metadata_path = self.persist_dir / _METADATA_FILENAME

        if not index_path.exists() or not metadata_path.exists():
            logger.info("No persisted vector store found - starting fresh")
            return

        try:
            # Load FAISS index
            self._index = faiss.read_index(str(index_path))

            # Load metadata
            metadata_payload = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
            self._texts = metadata_payload.get("texts", [])
            self._metadatas = metadata_payload.get("metadatas", [])
            self._dimension = metadata_payload.get("dimension")

            logger.info(
                f"Vector store loaded from {self.persist_dir}: "
                f"{self._index.ntotal} vectors, {len(self._texts)} documents"
            )

        except Exception as exc:
            logger.error(
                f"Failed to load vector store: {exc}", exc_info=True
            )
            raise RuntimeError(f"Vector store load failed: {exc}") from exc


# 
# Module-Level Convenience Functions
# 

_singleton_manager: Optional[VectorStoreManager] = None
_singleton_lock: threading.Lock = threading.Lock()


def _get_manager() -> VectorStoreManager:
    """
    Get or create the module-level singleton VectorStoreManager.

    Returns:
        The singleton VectorStoreManager instance.
    """
    global _singleton_manager
    if _singleton_manager is None:
        with _singleton_lock:
            if _singleton_manager is None:
                _singleton_manager = VectorStoreManager()
                # Attempt to load any persisted data
                try:
                    _singleton_manager.load()
                except RuntimeError:
                    logger.warning(
                        "Failed to load persisted vector store; "
                        "starting with empty store"
                    )
    return _singleton_manager


def index_documents(
    texts: list[str],
    metadatas: list[dict[str, Any]] | None = None,
) -> int:
    """
    Index documents using the module-level singleton VectorStoreManager.

    Convenience function that wraps VectorStoreManager.index_documents().

    Args:
        texts: List of text strings to index.
        metadatas: Optional list of metadata dicts, one per text.

    Returns:
        Total number of documents in the store after insertion.

    Example:
        >>> from tools.vectorstore import index_documents
        >>> count = index_documents(["doc1", "doc2"])
    """
    manager = _get_manager()
    return manager.index_documents(texts, metadatas)


def query_vectorstore(
    query: str,
    k: int = 5,
) -> list[dict[str, Any]]:
    """
    Query the vector store using the module-level singleton VectorStoreManager.

    Convenience function that wraps VectorStoreManager.query().

    Args:
        query: The query text to search for.
        k: Number of top results to return (default: 5).

    Returns:
        List of result dicts with text, metadata, score, and rank.

    Example:
        >>> from tools.vectorstore import query_vectorstore
        >>> results = query_vectorstore("attention mechanism", k=3)
    """
    manager = _get_manager()
    return manager.query(query, k)
