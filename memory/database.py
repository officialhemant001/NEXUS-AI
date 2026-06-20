"""
JARVIS AI — SQLite Database Layer
===================================
Manages the SQLite database schema and all low-level DB operations.

Tables:
- conversations: Full conversation history
- user_preferences: Key-value personal preferences
- notes: User notes
- tasks: To-do tasks
- reminders: Scheduled reminders
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiofiles

from config.settings import settings

logger = logging.getLogger(__name__)


class Database:
    """
    Async-compatible SQLite database wrapper.

    Uses a single persistent connection with WAL mode for
    concurrent read performance. Write operations are serialized
    via asyncio locks to prevent corruption.
    """

    def __init__(self) -> None:
        self._db_path = settings.sqlite_db_path
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        logger.info("Database at: %s", self._db_path)

    async def initialize(self) -> None:
        """Open the database and create all tables."""
        # Register explicit datetime adapter/converter (fixes Python 3.12+ warnings)
        sqlite3.register_adapter(datetime, lambda dt: dt.isoformat())
        sqlite3.register_converter(
            "TIMESTAMP",
            lambda s: datetime.fromisoformat(s.decode()),
        )

        self._conn = sqlite3.connect(
            str(self._db_path),
            check_same_thread=False,
            detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
        )
        self._conn.row_factory = sqlite3.Row
        # Enable WAL for better concurrent reads
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        await self._create_schema()
        logger.info("Database initialised.")

    async def _create_schema(self) -> None:
        """Create all tables if they don't exist."""
        schema = """
        CREATE TABLE IF NOT EXISTS conversations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            role        TEXT    NOT NULL CHECK(role IN ('user', 'assistant', 'tool')),
            content     TEXT    NOT NULL,
            tool_name   TEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS user_preferences (
            key         TEXT    PRIMARY KEY,
            value       TEXT    NOT NULL,
            updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS notes (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            content     TEXT    NOT NULL,
            tags        TEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT    NOT NULL,
            priority    TEXT    NOT NULL DEFAULT 'medium'
                        CHECK(priority IN ('low', 'medium', 'high')),
            completed   BOOLEAN NOT NULL DEFAULT 0,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS reminders (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            title       TEXT    NOT NULL,
            remind_at   TIMESTAMP NOT NULL,
            fired       BOOLEAN NOT NULL DEFAULT 0,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE INDEX IF NOT EXISTS idx_conversations_created ON conversations(created_at);
        CREATE INDEX IF NOT EXISTS idx_reminders_time ON reminders(remind_at, fired);
        CREATE INDEX IF NOT EXISTS idx_tasks_completed ON tasks(completed);
        """
        async with self._lock:
            self._conn.executescript(schema)
            self._conn.commit()

    # ──────────────────────────────────────────────────────────────
    # Conversation
    # ──────────────────────────────────────────────────────────────

    async def save_conversation_turn(
        self, role: str, content: str, tool_name: str | None = None
    ) -> None:
        async with self._lock:
            self._conn.execute(
                "INSERT INTO conversations (role, content, tool_name) VALUES (?, ?, ?)",
                (role, content, tool_name),
            )
            self._conn.commit()

    async def get_recent_conversations(self, limit: int = 20) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT role, content, tool_name, created_at FROM conversations "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = cursor.fetchall()
        return [dict(r) for r in reversed(rows)]

    # ──────────────────────────────────────────────────────────────
    # Preferences
    # ──────────────────────────────────────────────────────────────

    async def set_preference(self, key: str, value: str) -> None:
        async with self._lock:
            self._conn.execute(
                "INSERT INTO user_preferences (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, value, datetime.now(timezone.utc)),
            )
            self._conn.commit()

    async def get_preference(self, key: str) -> str | None:
        cursor = self._conn.execute(
            "SELECT value FROM user_preferences WHERE key = ?", (key,)
        )
        row = cursor.fetchone()
        return row["value"] if row else None

    async def get_all_preferences(self) -> dict[str, str]:
        cursor = self._conn.execute("SELECT key, value FROM user_preferences")
        return {row["key"]: row["value"] for row in cursor.fetchall()}

    # ──────────────────────────────────────────────────────────────
    # Notes
    # ──────────────────────────────────────────────────────────────

    async def add_note(self, content: str, tags: str = "") -> int:
        async with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO notes (content, tags) VALUES (?, ?)", (content, tags)
            )
            self._conn.commit()
            return cursor.lastrowid

    async def get_recent_notes(self, limit: int = 10) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT id, content, tags, created_at FROM notes ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in cursor.fetchall()]

    async def delete_note(self, note_id: int) -> bool:
        async with self._lock:
            cursor = self._conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            self._conn.commit()
            return cursor.rowcount > 0

    # ──────────────────────────────────────────────────────────────
    # Tasks
    # ──────────────────────────────────────────────────────────────

    async def add_task(self, title: str, priority: str = "medium") -> int:
        async with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO tasks (title, priority) VALUES (?, ?)", (title, priority)
            )
            self._conn.commit()
            return cursor.lastrowid

    async def get_tasks(self, include_completed: bool = False) -> list[dict]:
        query = "SELECT id, title, priority, completed, created_at FROM tasks"
        if not include_completed:
            query += " WHERE completed = 0"
        query += " ORDER BY CASE priority WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END, created_at"
        cursor = self._conn.execute(query)
        return [dict(r) for r in cursor.fetchall()]

    async def complete_task(self, task_id: int) -> bool:
        async with self._lock:
            cursor = self._conn.execute(
                "UPDATE tasks SET completed=1, completed_at=? WHERE id=?",
                (datetime.now(timezone.utc), task_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    # ──────────────────────────────────────────────────────────────
    # Reminders
    # ──────────────────────────────────────────────────────────────

    async def add_reminder(self, title: str, remind_at: datetime) -> int:
        async with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO reminders (title, remind_at) VALUES (?, ?)",
                (title, remind_at),
            )
            self._conn.commit()
            return cursor.lastrowid

    async def get_pending_reminders(self) -> list[dict]:
        now = datetime.now(timezone.utc)
        cursor = self._conn.execute(
            "SELECT id, title, remind_at FROM reminders WHERE fired=0 AND remind_at <= ?",
            (now,),
        )
        return [dict(r) for r in cursor.fetchall()]

    async def mark_reminder_fired(self, reminder_id: int) -> None:
        async with self._lock:
            self._conn.execute(
                "UPDATE reminders SET fired=1 WHERE id=?", (reminder_id,)
            )
            self._conn.commit()

    async def get_all_reminders(self) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT id, title, remind_at, fired FROM reminders ORDER BY remind_at"
        )
        return [dict(r) for r in cursor.fetchall()]

    async def close(self) -> None:
        if self._conn:
            self._conn.close()
            logger.info("Database connection closed.")
