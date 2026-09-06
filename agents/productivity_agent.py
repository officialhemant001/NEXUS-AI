"""
JARVIS AI — Productivity Agent
================================
Manages notes, tasks, and reminders with real persistence.

Features:
- Notes: Create and retrieve text notes (stored in SQLite + vector memory)
- Tasks: To-do list with priorities and completion tracking
- Reminders: Scheduled notifications via background thread
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Awaitable

from dateutil import parser as date_parser

from memory.database import Database

logger = logging.getLogger(__name__)


class ProductivityAgent:
    """
    Agent for productivity features: notes, tasks, reminders.

    Reminders are checked in a background thread every 30 seconds.
    When a reminder fires, the on_reminder callback is called with the
    reminder text (so JARVIS can speak it aloud).
    """

    def __init__(
        self,
        db: Database,
        on_reminder: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self._db = db
        self._on_reminder = on_reminder
        self._reminder_thread: threading.Thread | None = None
        self._reminder_loop: asyncio.AbstractEventLoop | None = None
        self._running = False
        logger.info("ProductivityAgent initialised.")

    def start_reminder_scheduler(self, loop: asyncio.AbstractEventLoop) -> None:
        """Start the background reminder checker."""
        self._reminder_loop = loop
        self._running = True
        self._reminder_thread = threading.Thread(
            target=self._reminder_scheduler_loop,
            name="ReminderScheduler",
            daemon=True,
        )
        self._reminder_thread.start()
        logger.info("Reminder scheduler started.")

    def stop_reminder_scheduler(self) -> None:
        """Stop the background reminder checker."""
        self._running = False
        logger.info("Reminder scheduler stopped.")

    # ──────────────────────────────────────────────────────────────
    # Notes
    # ──────────────────────────────────────────────────────────────

    async def add_note(self, content: str) -> str:
        """Save a note."""
        if not content.strip():
            return "Note content cannot be empty."
        note_id = await self._db.add_note(content)
        logger.info("Note added (id=%d): %.60s", note_id, content)
        return f"Note saved (ID: {note_id}): '{content[:80]}'"

    async def list_notes(self, limit: int = 10) -> str:
        """Return formatted list of recent notes."""
        notes = await self._db.get_recent_notes(limit)
        if not notes:
            return "You have no saved notes."

        lines = [f"Your {len(notes)} most recent notes:"]
        for note in notes:
            dt = self._format_dt(note.get("created_at", ""))
            lines.append(f"  [{note['id']}] {note['content'][:100]}  ({dt})")
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────
    # Tasks
    # ──────────────────────────────────────────────────────────────

    async def add_task(self, title: str, priority: str = "medium") -> str:
        """Add a task with the specified priority."""
        if not title.strip():
            return "Task title cannot be empty."
        priority = priority.lower()
        if priority not in ("low", "medium", "high"):
            priority = "medium"
        task_id = await self._db.add_task(title, priority)
        logger.info("Task added (id=%d, priority=%s): %s", task_id, priority, title)
        return f"Task added (ID: {task_id}): '{title}' [{priority} priority]"

    async def list_tasks(self) -> str:
        """Return formatted list of pending tasks sorted by priority."""
        tasks = await self._db.get_tasks(include_completed=False)
        if not tasks:
            return "Your task list is empty. Well done!"

        priority_icons = {"high": "🔴", "medium": "🟡", "low": "🟢"}
        lines = [f"You have {len(tasks)} pending task(s):"]
        for task in tasks:
            icon = priority_icons.get(task.get("priority", "medium"), "⚪")
            lines.append(f"  {icon} [{task['id']}] {task['title']} ({task.get('priority', 'medium')})")
        return "\n".join(lines)

    async def complete_task(self, task_id: int) -> str:
        """Mark a task as complete."""
        success = await self._db.complete_task(task_id)
        if success:
            logger.info("Task completed: id=%d", task_id)
            return f"Task {task_id} marked as complete. Great work!"
        return f"Task ID {task_id} not found."

    # ──────────────────────────────────────────────────────────────
    # Reminders
    # ──────────────────────────────────────────────────────────────

    async def set_reminder(self, title: str, time_str: str) -> str:
        """
        Set a reminder.

        Args:
            title: Reminder title/description.
            time_str: Natural language or ISO datetime string.
                      Examples: "in 30 minutes", "2024-01-15 14:30", "tomorrow at 9am"

        Returns:
            Confirmation message.
        """
        if not title or not time_str:
            return "Both title and time are required for a reminder."

        try:
            remind_at = date_parser.parse(time_str, fuzzy=True)
            # Make it timezone-aware in UTC
            if remind_at.tzinfo is None:
                remind_at = remind_at.astimezone().astimezone(timezone.utc)
            else:
                remind_at = remind_at.astimezone(timezone.utc)

            if remind_at < datetime.now(timezone.utc):
                return f"Reminder time '{time_str}' is in the past. Please provide a future time."
        except (ValueError, OverflowError) as e:
            return f"Could not parse time '{time_str}': {str(e)}. Try formats like '2024-01-15 14:30' or 'tomorrow at 9am'."

        reminder_id = await self._db.add_reminder(title, remind_at)
        remind_at_local = remind_at.astimezone()
        formatted_time = remind_at_local.strftime("%A, %B %d at %I:%M %p")
        logger.info("Reminder set (id=%d): '%s' at %s", reminder_id, title, formatted_time)
        return f"Reminder set: '{title}' on {formatted_time}"

    async def list_reminders(self) -> str:
        """List all reminders."""
        reminders = await self._db.get_all_reminders()
        if not reminders:
            return "No reminders set."

        now = datetime.utcnow()
        lines = ["Your reminders:"]
        for r in reminders:
            fired = r.get("fired", False)
            remind_at = r.get("remind_at")
            status = "✓ Fired" if fired else "⏰ Pending"
            lines.append(
                f"  [{r['id']}] {r['title']} — {remind_at} [{status}]"
            )
        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────
    # Background Scheduler
    # ──────────────────────────────────────────────────────────────

    def _reminder_scheduler_loop(self) -> None:
        """Background thread: check for due reminders every 30 seconds."""
        # Brief pause on boot so initial assistant startup completes cleanly
        time.sleep(5)
        while self._running:
            try:
                if self._reminder_loop and self._reminder_loop.is_running():
                    future = asyncio.run_coroutine_threadsafe(
                        self._check_reminders(), self._reminder_loop
                    )
                    future.result(timeout=10)
            except Exception as e:
                logger.error("Reminder scheduler error: %s", e)
            time.sleep(30)

    async def _check_reminders(self) -> None:
        """Check for and fire due reminders."""
        pending = await self._db.get_pending_reminders()
        for reminder in pending:
            logger.info("Firing reminder: %s", reminder["title"])
            await self._db.mark_reminder_fired(reminder["id"])
            if self._on_reminder:
                await self._on_reminder(f"Reminder: {reminder['title']}")

    @staticmethod
    def _format_dt(dt_str: str) -> str:
        """Format a datetime string for display."""
        try:
            dt = datetime.fromisoformat(str(dt_str))
            return dt.strftime("%b %d, %H:%M")
        except Exception:
            return str(dt_str)
