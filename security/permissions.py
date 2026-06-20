"""
JARVIS AI — Permission & Security Manager
==========================================
Enforces security policies for all agent actions.

Responsibilities:
- Shell command allowlist/denylist validation
- Destructive action confirmation (voice or text)
- Safe path checking (no system directories)
- Audit logging of all sensitive operations
- Rate limiting for automation actions
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Awaitable

from config.settings import settings

logger = logging.getLogger(__name__)

# System directories that should never be touched without explicit confirmation
PROTECTED_PATHS = {
    "C:\\Windows",
    "C:\\Program Files",
    "C:\\Program Files (x86)",
    "C:\\System Volume Information",
    "%SYSTEMROOT%",
    "%WINDIR%",
}

# Commands that are always blocked
ALWAYS_BLOCKED_COMMANDS = [
    r"^format\s+",
    r"shutdown\s+/[sfr]",
    r"del\s+/[fsq]+\s+",
    r"rd\s+/[sq]+\s+",
    r"rmdir\s+/[sq]+\s+",
    r"reg\s+delete",
    r"bcdedit",
    r"diskpart",
    r"cipher\s+/[wd]",
    r"net\s+user\s+\w+\s+/delete",
]

# Actions that require confirmation but can be allowed
DANGEROUS_ACTIONS = {
    "delete_file",
    "delete_folder",
    "format_drive",
    "uninstall_app",
    "kill_process",
    "run_script",
}


class PermissionManager:
    """
    Enforces security policies before any sensitive action is executed.

    Integrates with the TTS/input system for voice confirmation.
    """

    def __init__(
        self,
        confirmation_callback: Callable[[str], Awaitable[bool]] | None = None,
    ) -> None:
        """
        Args:
            confirmation_callback: Async callable that asks the user for
                confirmation. Receives the action description, returns True/False.
                If None, falls back to console input.
        """
        self._confirm = confirmation_callback or self._console_confirm
        self._action_log: list[dict] = []
        self._rate_limits: dict[str, datetime] = {}

        # Build compiled blocked patterns
        all_blocked = list(ALWAYS_BLOCKED_COMMANDS) + [
            re.escape(cmd) for cmd in settings.blocked_commands
        ]
        self._blocked_patterns = [re.compile(p, re.IGNORECASE) for p in all_blocked]

        logger.info(
            "PermissionManager initialised. "
            "Confirmation required: %s, Blocked patterns: %d",
            settings.require_confirmation,
            len(self._blocked_patterns),
        )

    async def check_shell_command(self, command: str) -> bool:
        """
        Validate a shell command against security policies.

        Args:
            command: The shell command to validate.

        Returns:
            True if allowed, False if blocked.
        """
        if not command.strip():
            return False

        # Check always-blocked patterns
        for pattern in self._blocked_patterns:
            if pattern.search(command):
                logger.warning("BLOCKED command (pattern match): %s", command)
                self._log_action("shell", command, allowed=False, reason="blocked_pattern")
                return False

        self._log_action("shell", command, allowed=True)
        return True

    async def check_file_path(self, path: str) -> bool:
        """
        Check if a file path is safe to operate on.

        Blocks operations on protected system directories.
        Returns True if allowed.
        """
        try:
            resolved = Path(path).resolve()
            path_str = str(resolved).upper()

            for protected in PROTECTED_PATHS:
                if path_str.startswith(protected.upper()):
                    logger.warning("BLOCKED path (system directory): %s", resolved)
                    self._log_action("file", path, allowed=False, reason="system_path")
                    return False

            self._log_action("file", path, allowed=True)
            return True
        except Exception as e:
            logger.error("Path check error for '%s': %s", path, e)
            return False

    async def check_destructive_action(self, description: str) -> bool:
        """
        Prompt the user to confirm a potentially destructive action.

        Args:
            description: Human-readable description of the action.

        Returns:
            True if confirmed, False if denied.
        """
        if not settings.require_confirmation:
            logger.info("Confirmation bypassed (REQUIRE_CONFIRMATION=false): %s", description)
            return True

        logger.info("Requesting confirmation for: %s", description)
        confirmed = await self._confirm(description)

        self._log_action(
            "destructive",
            description,
            allowed=confirmed,
            reason="user_confirmed" if confirmed else "user_denied",
        )
        return confirmed

    def check_rate_limit(self, action_type: str, min_interval_sec: float = 1.0) -> bool:
        """
        Enforce rate limiting for automation actions.

        Returns True if action is allowed (enough time since last call).
        """
        now = datetime.now(timezone.utc)
        last = self._rate_limits.get(action_type)
        if last and (now - last).total_seconds() < min_interval_sec:
            logger.warning(
                "Rate limit hit for action '%s' (min interval %.1fs)", action_type, min_interval_sec
            )
            return False
        self._rate_limits[action_type] = now
        return True

    def get_audit_log(self, limit: int = 50) -> list[dict]:
        """Return the last N audit log entries."""
        return self._action_log[-limit:]

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    def _log_action(
        self,
        action_type: str,
        description: str,
        allowed: bool,
        reason: str = "ok",
    ) -> None:
        """Append to in-memory audit log."""
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": action_type,
            "description": description[:200],
            "allowed": allowed,
            "reason": reason,
        }
        self._action_log.append(entry)
        level = logging.INFO if allowed else logging.WARNING
        logger.log(level, "[AUDIT] %s | %s | allowed=%s", action_type, description[:80], allowed)

    @staticmethod
    async def _console_confirm(description: str) -> bool:
        """
        Console-based confirmation fallback.
        In voice mode this is overridden by the TTS/STT confirmation flow.
        """
        print(f"\n⚠️  Confirmation required: {description}")
        print("Type 'yes' to confirm, anything else to cancel: ", end="", flush=True)
        loop = asyncio.get_running_loop()
        try:
            response = await loop.run_in_executor(None, input)
            return response.strip().lower() in ("yes", "y", "confirm", "ok")
        except Exception:
            return False
