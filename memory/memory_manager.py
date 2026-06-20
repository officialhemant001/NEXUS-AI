"""
JARVIS AI — Memory Manager
============================
Unified interface for all memory operations:
- Short-term: In-process conversation buffer (last N turns)
- Long-term: SQLite persistent storage
- Semantic: ChromaDB vector store for fuzzy recall

This is the single point of contact for all memory operations in the system.
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import datetime
from typing import Any

from memory.database import Database
from memory.vector_memory import VectorMemory

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Manages all JARVIS memory layers:

    1. Short-term buffer (in-memory deque) — fast, ephemeral
    2. SQLite — structured, persistent, queryable
    3. ChromaDB — semantic vector recall

    Usage:
        memory = MemoryManager()
        await memory.initialize()
        await memory.store_preference("user_name", "Alex")
        name = await memory.get_preference("user_name")
    """

    def __init__(self, max_short_term: int = 20) -> None:
        self._db = Database()
        self._vector = VectorMemory()
        self._short_term: deque[dict] = deque(maxlen=max_short_term)
        logger.info("MemoryManager created (short_term_capacity=%d).", max_short_term)

    async def initialize(self) -> None:
        """Initialize database and vector store."""
        await self._db.initialize()
        logger.info("MemoryManager ready.")

    # ──────────────────────────────────────────────────────────────
    # Conversation Memory
    # ──────────────────────────────────────────────────────────────

    async def store_conversation_turn(self, user_text: str, assistant_text: str) -> None:
        """
        Persist a conversation turn to SQLite and add to short-term buffer.
        Also adds to vector store for semantic recall.
        """
        # Short-term buffer
        self._short_term.append({"role": "user", "content": user_text, "time": datetime.utcnow()})
        self._short_term.append({"role": "assistant", "content": assistant_text, "time": datetime.utcnow()})

        # SQLite
        await self._db.save_conversation_turn("user", user_text)
        await self._db.save_conversation_turn("assistant", assistant_text)

        # Vector store — embed the full turn for semantic recall
        combined = f"User: {user_text}\nAssistant: {assistant_text}"
        await self._vector.add(
            text=combined,
            metadata={"role": "conversation", "date": datetime.utcnow().isoformat()},
        )

    def get_short_term(self) -> list[dict]:
        """Return all short-term context as a list."""
        return list(self._short_term)

    async def get_recent_history(self, limit: int = 10) -> list[dict]:
        """Get recent conversation history from SQLite."""
        return await self._db.get_recent_conversations(limit)

    # ──────────────────────────────────────────────────────────────
    # User Preferences
    # ──────────────────────────────────────────────────────────────

    async def store_preference(self, key: str, value: str) -> None:
        """Store a user preference (key-value) to SQLite."""
        await self._db.set_preference(key.lower().replace(" ", "_"), value)
        # Also embed for semantic discovery
        await self._vector.add(
            text=f"User preference: {key} = {value}",
            metadata={"type": "preference", "key": key},
        )
        logger.info("Preference stored: %s = %s", key, value)

    async def get_preference(self, key: str) -> str | None:
        """Retrieve a specific preference by key."""
        return await self._db.get_preference(key.lower().replace(" ", "_"))

    async def get_all_preferences(self) -> dict[str, str]:
        """Return all stored user preferences."""
        return await self._db.get_all_preferences()

    # ──────────────────────────────────────────────────────────────
    # Semantic Recall
    # ──────────────────────────────────────────────────────────────

    async def semantic_recall(self, query: str, top_k: int = 3) -> str:
        """
        Query vector memory for semantically similar past content.

        Args:
            query: Natural language query.
            top_k: Number of results to retrieve.

        Returns:
            Formatted string of relevant past context, or empty string.
        """
        results = await self._vector.query(query, top_k=top_k)
        if not results:
            return ""

        lines = []
        for r in results:
            score = r["score"]
            text = r["text"][:200]  # Truncate for context injection
            lines.append(f"[Relevance: {score:.2f}] {text}")

        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────
    # Notes
    # ──────────────────────────────────────────────────────────────

    async def store_note(self, content: str) -> int:
        """Save a note to SQLite and index in vector store."""
        note_id = await self._db.add_note(content)
        await self._vector.add(
            text=f"Note: {content}",
            metadata={"type": "note", "id": str(note_id)},
        )
        logger.info("Note stored (id=%d): %.60s", note_id, content)
        return note_id

    async def get_recent_notes(self, limit: int = 5) -> str:
        """Return formatted recent notes as a string."""
        notes = await self._db.get_recent_notes(limit)
        if not notes:
            return "No notes found."

        lines = [f"Your recent notes:"]
        for note in notes:
            dt = note.get("created_at", "")
            lines.append(f"  [{note['id']}] {note['content']} (saved: {dt})")
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────
    # Stats
    # ──────────────────────────────────────────────────────────────

    async def get_stats(self) -> dict[str, Any]:
        """Return memory usage statistics."""
        prefs = await self._db.get_all_preferences()
        notes = await self._db.get_recent_notes(100)
        vec_count = await self._vector.count()

        return {
            "short_term_messages": len(self._short_term),
            "stored_preferences": len(prefs),
            "notes": len(notes),
            "vector_documents": vec_count,
        }

    async def close(self) -> None:
        """Close database connection."""
        await self._db.close()
