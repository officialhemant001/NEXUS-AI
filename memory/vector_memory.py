"""
JARVIS AI — ChromaDB Vector Memory
=====================================
Semantic long-term memory using ChromaDB and sentence-transformers.

Stores conversation snippets as embeddings for semantic recall.
Allows JARVIS to answer: "What did I say about Python last week?"

Features:
- Persistent ChromaDB on local disk (no server required)
- sentence-transformers embeddings (all-MiniLM-L6-v2)
- Cosine similarity search
- Metadata filtering (date, role, topic)
- Duplicate detection
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

from config.settings import settings

logger = logging.getLogger(__name__)


class VectorMemory:
    """
    ChromaDB-backed semantic memory store.

    Embeds text and retrieves semantically similar past content.
    """

    def __init__(self) -> None:
        self._client = None
        self._collection = None
        self._embedding_fn = None
        self._initialized = False
        logger.info("VectorMemory: will initialize ChromaDB on first use.")

    def _ensure_initialized(self) -> None:
        """Lazy initialisation — ChromaDB loads slowly."""
        if self._initialized:
            return
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            from chromadb.utils import embedding_functions

            self._client = chromadb.PersistentClient(
                path=str(settings.chroma_persist_dir),
            )

            try:
                self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=settings.embedding_model
                )
            except Exception as embed_err:
                logger.warning(
                    "SentenceTransformer embedding function unavailable (%s). Falling back to ChromaDB DefaultEmbeddingFunction (ONNX).",
                    embed_err,
                )
                self._embedding_fn = embedding_functions.DefaultEmbeddingFunction()

            self._collection = self._client.get_or_create_collection(
                name="jarvis_memory",
                embedding_function=self._embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

            self._initialized = True
            count = self._collection.count()
            logger.info(
                "VectorMemory initialised. Collection: jarvis_memory, Documents: %d", count
            )
        except Exception as e:
            logger.error("VectorMemory init failed: %s. Semantic recall disabled.", e)

    async def add(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> bool:
        """
        Add a text document to vector memory.

        Args:
            text: Text content to embed and store.
            metadata: Optional metadata (date, role, topic, etc.)
            doc_id: Optional unique ID (auto-generated from hash if not provided).

        Returns:
            True if added, False if duplicate or error.
        """
        self._ensure_initialized()
        if not self._collection:
            return False

        try:
            _id = doc_id or self._text_id(text)

            # Check for duplicate
            existing = self._collection.get(ids=[_id])
            if existing and existing.get("ids"):
                logger.debug("Duplicate document skipped: %s", _id)
                return False

            meta = {
                "timestamp": datetime.utcnow().isoformat(),
                "char_count": len(text),
                **(metadata or {}),
            }

            self._collection.add(
                ids=[_id],
                documents=[text],
                metadatas=[meta],
            )
            logger.debug("Vector memory: added document (id=%s, len=%d)", _id, len(text))
            return True

        except Exception as e:
            logger.error("VectorMemory.add failed: %s", e)
            return False

    async def query(
        self,
        query_text: str,
        top_k: int = 5,
        where: dict | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most semantically similar documents.

        Args:
            query_text: The text to search for.
            top_k: Number of results to return.
            where: Optional ChromaDB metadata filter.

        Returns:
            List of dicts with 'text', 'score', 'metadata'.
        """
        self._ensure_initialized()
        if not self._collection or self._collection.count() == 0:
            return []

        try:
            results = self._collection.query(
                query_texts=[query_text],
                n_results=min(top_k, self._collection.count()),
                where=where,
                include=["documents", "distances", "metadatas"],
            )

            output = []
            docs = results.get("documents", [[]])[0]
            dists = results.get("distances", [[]])[0]
            metas = results.get("metadatas", [[]])[0]

            for doc, dist, meta in zip(docs, dists, metas):
                # Cosine distance → similarity score
                score = 1.0 - dist
                if score > 0.3:  # Filter very low relevance
                    output.append({"text": doc, "score": score, "metadata": meta})

            return output

        except Exception as e:
            logger.error("VectorMemory.query failed: %s", e)
            return []

    async def delete(self, doc_id: str) -> bool:
        """Delete a document by ID."""
        self._ensure_initialized()
        if not self._collection:
            return False
        try:
            self._collection.delete(ids=[doc_id])
            return True
        except Exception as e:
            logger.error("VectorMemory.delete failed: %s", e)
            return False

    async def count(self) -> int:
        """Return total number of stored documents."""
        self._ensure_initialized()
        if not self._collection:
            return 0
        return self._collection.count()

    @staticmethod
    def _text_id(text: str) -> str:
        """Generate a deterministic ID from text content."""
        return hashlib.md5(text.encode()).hexdigest()
