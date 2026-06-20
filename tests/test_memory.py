"""
Tests for JARVIS AI Memory system.
"""

from __future__ import annotations

import asyncio
import pytest
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
async def temp_db():
    """Create a temporary SQLite database for testing."""
    tmpdir = tempfile.TemporaryDirectory()
    try:
        from config.settings import get_settings
        settings = get_settings()
        # Override db path for tests
        db_path = Path(tmpdir.name) / "test_jarvis.db"

        from memory.database import Database
        db = Database()
        db._db_path = db_path
        await db.initialize()
        yield db
        await db.close()
    finally:
        try:
            tmpdir.cleanup()
        except Exception:
            pass


@pytest.mark.asyncio
async def test_database_preference_store_and_retrieve(temp_db):
    """Test storing and retrieving user preferences."""
    await temp_db.set_preference("user_name", "Alex")
    result = await temp_db.get_preference("user_name")
    assert result == "Alex"


@pytest.mark.asyncio
async def test_database_preference_update(temp_db):
    """Test updating an existing preference."""
    await temp_db.set_preference("user_name", "Alice")
    await temp_db.set_preference("user_name", "Bob")
    result = await temp_db.get_preference("user_name")
    assert result == "Bob"


@pytest.mark.asyncio
async def test_database_missing_preference(temp_db):
    """Test retrieving a non-existent preference."""
    result = await temp_db.get_preference("nonexistent_key")
    assert result is None


@pytest.mark.asyncio
async def test_database_add_and_list_notes(temp_db):
    """Test adding and listing notes."""
    note_id = await temp_db.add_note("Buy groceries")
    assert note_id > 0

    notes = await temp_db.get_recent_notes(limit=10)
    assert len(notes) >= 1
    assert any(n["content"] == "Buy groceries" for n in notes)


@pytest.mark.asyncio
async def test_database_task_lifecycle(temp_db):
    """Test full task lifecycle: add → list → complete."""
    task_id = await temp_db.add_task("Write unit tests", "high")
    assert task_id > 0

    tasks = await temp_db.get_tasks()
    assert any(t["id"] == task_id for t in tasks)

    success = await temp_db.complete_task(task_id)
    assert success is True

    # Completed task should not appear in pending list
    tasks = await temp_db.get_tasks(include_completed=False)
    assert not any(t["id"] == task_id for t in tasks)


@pytest.mark.asyncio
async def test_database_save_and_get_conversations(temp_db):
    """Test conversation history persistence."""
    await temp_db.save_conversation_turn("user", "Hello JARVIS")
    await temp_db.save_conversation_turn("assistant", "Hello! How can I help?")

    history = await temp_db.get_recent_conversations(limit=10)
    assert len(history) >= 2
    roles = [h["role"] for h in history]
    assert "user" in roles
    assert "assistant" in roles


@pytest.mark.asyncio
async def test_database_get_all_preferences(temp_db):
    """Test retrieving all preferences."""
    await temp_db.set_preference("name", "Alex")
    await temp_db.set_preference("city", "Mumbai")

    all_prefs = await temp_db.get_all_preferences()
    assert "name" in all_prefs
    assert "city" in all_prefs
    assert all_prefs["name"] == "Alex"
