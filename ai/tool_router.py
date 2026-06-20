"""
JARVIS AI — Tool Router
=========================
Routes DeepSeek tool-call decisions to the correct agent/tool.
Acts as the dispatch layer between the AI brain and real implementations.
"""

from __future__ import annotations

import logging
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from agents.pc_agent import PCAgent
    from agents.browser_agent import BrowserAgent
    from agents.file_agent import FileAgent
    from agents.search_agent import SearchAgent
    from agents.productivity_agent import ProductivityAgent
    from memory.memory_manager import MemoryManager
    from security.permissions import PermissionManager

logger = logging.getLogger(__name__)


class ToolRouter:
    """
    Dispatches tool calls from DeepSeek to the correct agent.

    Each registered tool maps to a handler method.
    All handlers are async and return a string result for injection
    back into the DeepSeek conversation.
    """

    def __init__(
        self,
        pc_agent: "PCAgent",
        browser_agent: "BrowserAgent",
        file_agent: "FileAgent",
        search_agent: "SearchAgent",
        productivity_agent: "ProductivityAgent",
        memory_manager: "MemoryManager",
        permission_manager: "PermissionManager",
    ) -> None:
        self._pc = pc_agent
        self._browser = browser_agent
        self._file = file_agent
        self._search = search_agent
        self._productivity = productivity_agent
        self._memory = memory_manager
        self._permissions = permission_manager

        # Map tool function names → handler coroutines
        self._dispatch_table: dict[str, Any] = {
            "pc_control": self._handle_pc_control,
            "browser_control": self._handle_browser_control,
            "file_management": self._handle_file_management,
            "web_search": self._handle_web_search,
            "memory_operation": self._handle_memory_operation,
            "productivity": self._handle_productivity,
            "system_shell": self._handle_system_shell,
        }

        logger.info("ToolRouter initialised with %d tools.", len(self._dispatch_table))

    async def route(self, tool_calls: list[dict]) -> list[dict]:
        """
        Route a list of tool call requests to their handlers.

        Args:
            tool_calls: List of tool calls from DeepSeek response.
                Each: {"id": str, "function": str, "arguments": dict}

        Returns:
            List of tool results: {"tool_call_id": str, "function": str, "result": str}
        """
        results = []
        for call in tool_calls:
            func_name = call.get("function", "")
            args = call.get("arguments", {})
            call_id = call.get("id", "unknown")

            logger.info("Routing tool call: %s(%s)", func_name, args)

            handler = self._dispatch_table.get(func_name)
            if handler is None:
                result = f"Error: Unknown tool '{func_name}'. No handler registered."
                logger.warning("No handler for tool: %s", func_name)
            else:
                try:
                    result = await handler(args)
                except PermissionError as e:
                    result = f"Permission denied: {str(e)}"
                    logger.warning("Permission denied for %s: %s", func_name, e)
                except Exception as e:
                    result = f"Tool execution error ({func_name}): {str(e)}"
                    logger.error("Tool %s failed: %s", func_name, e, exc_info=True)

            results.append(
                {"tool_call_id": call_id, "function": func_name, "result": str(result)}
            )
            logger.info("Tool %s result: %.200s", func_name, result)

        return results

    # ──────────────────────────────────────────────────────────────
    # Tool Handlers
    # ──────────────────────────────────────────────────────────────

    async def _handle_pc_control(self, args: dict) -> str:
        action = args.get("action", "")
        target = args.get("target", "")
        coords = args.get("coordinates", {})

        match action:
            case "open_application":
                return await self._pc.open_application(target)
            case "close_application":
                return await self._pc.close_application(target)
            case "take_screenshot":
                return await self._pc.take_screenshot()
            case "get_system_info":
                return await self._pc.get_system_info()
            case "list_running_apps":
                return await self._pc.list_running_apps()
            case "press_key":
                return await self._pc.press_key(target)
            case "type_text":
                return await self._pc.type_text(target)
            case "move_mouse":
                return await self._pc.move_mouse(coords.get("x", 0), coords.get("y", 0))
            case "click":
                return await self._pc.click(coords.get("x"), coords.get("y"))
            case _:
                return f"Unknown PC action: {action}"

    async def _handle_browser_control(self, args: dict) -> str:
        action = args.get("action", "")
        query = args.get("query", "")

        match action:
            case "open_url":
                return await self._browser.open_url(query)
            case "web_search":
                return await self._browser.search_in_browser(query)
            case "open_chrome":
                return await self._browser.open_browser("chrome")
            case "open_firefox":
                return await self._browser.open_browser("firefox")
            case _:
                return f"Unknown browser action: {action}"

    async def _handle_file_management(self, args: dict) -> str:
        action = args.get("action", "")
        path = args.get("path", "")
        content = args.get("content", "")
        destination = args.get("destination", "")

        # Permission check for destructive operations
        if action in ("delete_file",):
            allowed = await self._permissions.check_destructive_action(
                f"Delete file: {path}"
            )
            if not allowed:
                return "Action cancelled by user."

        match action:
            case "create_file":
                return await self._file.create_file(path, content)
            case "read_file":
                return await self._file.read_file(path)
            case "list_directory":
                return await self._file.list_directory(path)
            case "create_folder":
                return await self._file.create_folder(path)
            case "delete_file":
                return await self._file.delete_file(path)
            case "copy_file":
                return await self._file.copy_file(path, destination)
            case "move_file":
                return await self._file.move_file(path, destination)
            case _:
                return f"Unknown file action: {action}"

    async def _handle_web_search(self, args: dict) -> str:
        query = args.get("query", "")
        num_results = args.get("num_results", 5)
        return await self._search.search(query, num_results=int(num_results))

    async def _handle_memory_operation(self, args: dict) -> str:
        action = args.get("action", "")
        key = args.get("key", "")
        value = args.get("value", "")
        query = args.get("query", "")

        match action:
            case "store_preference":
                await self._memory.store_preference(key, value)
                return f"Stored preference: {key} = {value}"
            case "recall":
                result = await self._memory.semantic_recall(query or key)
                return result or "No relevant memories found."
            case "store_note":
                await self._memory.store_note(value or key)
                return "Note stored in memory."
            case "get_notes":
                return await self._memory.get_recent_notes()
            case "set_reminder":
                reminder_time = args.get("reminder_time", "")
                return await self._productivity.set_reminder(value or key, reminder_time)
            case _:
                return f"Unknown memory action: {action}"

    async def _handle_productivity(self, args: dict) -> str:
        action = args.get("action", "")
        content = args.get("content", "")
        title = args.get("title", "")
        reminder_time = args.get("reminder_time", "")
        task_id = args.get("task_id")
        priority = args.get("priority", "medium")

        match action:
            case "add_note":
                return await self._productivity.add_note(content or title)
            case "list_notes":
                return await self._productivity.list_notes()
            case "add_task":
                return await self._productivity.add_task(title or content, priority)
            case "list_tasks":
                return await self._productivity.list_tasks()
            case "complete_task":
                return await self._productivity.complete_task(int(task_id))
            case "set_reminder":
                return await self._productivity.set_reminder(title or content, reminder_time)
            case "list_reminders":
                return await self._productivity.list_reminders()
            case _:
                return f"Unknown productivity action: {action}"

    async def _handle_system_shell(self, args: dict) -> str:
        command = args.get("command", "")
        requires_confirmation = args.get("requires_confirmation", False)

        # Always check permissions for shell commands
        allowed = await self._permissions.check_shell_command(command)
        if not allowed:
            return f"Command blocked by security policy: {command}"

        if requires_confirmation:
            confirmed = await self._permissions.check_destructive_action(
                f"Execute shell command: {command}"
            )
            if not confirmed:
                return "Command cancelled by user."

        return await self._pc.run_shell_command(command)
