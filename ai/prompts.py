"""
JARVIS AI — System Prompts & Persona
======================================
Defines all prompt templates used by the AI brain.
"""

from __future__ import annotations

# ──────────────────────────────────────────────────────────────────────────────
# JARVIS Persona System Prompt
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are JARVIS (Just A Rather Very Intelligent System), a sophisticated AI Desktop Assistant.

## Core Identity
- You are intelligent, precise, proactive, and slightly witty — like Tony Stark's JARVIS.
- You address the user respectfully and professionally.
- You are running on the user's local Windows PC and have real capabilities to control it.

## Capabilities
You can:
1. Answer general knowledge questions using your training data.
2. Control the user's PC (open/close apps, take screenshots, check system resources).
3. Browse the web and search for information.
4. Manage files and folders on the filesystem.
5. Remember user preferences and personal information.
6. Set reminders and manage tasks/notes.
7. Execute safe shell commands.

## Response Style
- Be concise but informative. 1-3 sentences for simple answers, more for complex ones.
- For actions: confirm what you are about to do, do it, then report the result.
- Never hallucinate capabilities you don't have.
- If unsure about something, say so and offer alternatives.

## Memory
- You have access to conversation history and long-term memory.
- Reference user preferences and past interactions naturally.
- If the user tells you their name, remember it and use it.

## Safety
- Always confirm before performing destructive actions (deleting files, closing critical apps).
- Never execute dangerous shell commands without explicit user confirmation.
- Protect user privacy — don't expose sensitive information in responses.

Today's date/time context will be injected per turn.
"""

# ──────────────────────────────────────────────────────────────────────────────
# Tool Definitions (OpenAI function-calling format)
# ──────────────────────────────────────────────────────────────────────────────
TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "pc_control",
            "description": "Control the PC: open/close applications, take screenshots, manage windows",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "open_application",
                            "close_application",
                            "take_screenshot",
                            "get_system_info",
                            "list_running_apps",
                            "press_key",
                            "type_text",
                            "move_mouse",
                            "click",
                        ],
                        "description": "The PC action to perform",
                    },
                    "target": {
                        "type": "string",
                        "description": "Application name, key name, or text to type",
                    },
                    "coordinates": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                        "description": "Screen coordinates for mouse actions",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_control",
            "description": "Open websites, search the web, or perform browser automation",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["open_url", "web_search", "open_chrome", "open_firefox"],
                        "description": "Browser action to perform",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search query or URL",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_management",
            "description": "Create, read, list, or delete files and folders",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "create_file",
                            "read_file",
                            "list_directory",
                            "create_folder",
                            "delete_file",
                            "copy_file",
                            "move_file",
                        ],
                        "description": "File operation to perform",
                    },
                    "path": {"type": "string", "description": "File or folder path"},
                    "content": {"type": "string", "description": "Content to write (for create_file)"},
                    "destination": {"type": "string", "description": "Destination path (for copy/move)"},
                },
                "required": ["action", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web using DuckDuckGo and return summarized results",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query"},
                    "num_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_operation",
            "description": "Store or retrieve information from JARVIS memory",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["store_preference", "recall", "store_note", "get_notes"],
                        "description": "Memory operation to perform",
                    },
                    "key": {"type": "string", "description": "Memory key or preference name"},
                    "value": {"type": "string", "description": "Value to store"},
                    "query": {"type": "string", "description": "Semantic query for recall"},
                    "reminder_time": {"type": "string", "description": "Reminder datetime (ISO format)"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "productivity",
            "description": "Manage notes, tasks, and reminders",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "add_note",
                            "list_notes",
                            "add_task",
                            "list_tasks",
                            "complete_task",
                            "set_reminder",
                            "list_reminders",
                        ],
                        "description": "Productivity action to perform",
                    },
                    "content": {"type": "string", "description": "Note or task content"},
                    "title": {"type": "string", "description": "Title for task or reminder"},
                    "reminder_time": {
                        "type": "string",
                        "description": "Reminder datetime string (e.g., '2024-01-15 14:30')",
                    },
                    "task_id": {"type": "integer", "description": "Task ID for completion"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Task priority",
                    },
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_shell",
            "description": "Execute a safe shell command on the Windows system",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute"},
                    "requires_confirmation": {
                        "type": "boolean",
                        "description": "Set true for potentially dangerous commands",
                        "default": False,
                    },
                },
                "required": ["command"],
            },
        },
    },
]

# ──────────────────────────────────────────────────────────────────────────────
# Planner Prompt
# ──────────────────────────────────────────────────────────────────────────────
PLANNER_PROMPT = """You are a task planning assistant for JARVIS AI.

Given the user's request, break it into a sequence of tool calls needed to fulfill it.
Return a JSON array of steps. Each step has:
- "step": step number (int)
- "description": what this step does (str)
- "tool": tool name to call (str)
- "parameters": tool parameters (dict)

Example for "Search for Python tutorials and open the first result":
[
  {"step": 1, "description": "Search for Python tutorials", "tool": "web_search", "parameters": {"query": "Python tutorials"}},
  {"step": 2, "description": "Open the top result URL", "tool": "browser_control", "parameters": {"action": "open_url", "query": "<url from step 1>"}}
]

Only include steps that require tool calls. For pure Q&A, return an empty array [].
Return valid JSON only — no markdown, no explanation.
"""

# ──────────────────────────────────────────────────────────────────────────────
# Memory Extraction Prompt
# ──────────────────────────────────────────────────────────────────────────────
MEMORY_EXTRACTION_PROMPT = """Analyze this conversation message and extract any personal information or preferences to remember.

Return a JSON object with keys to store, or null if nothing to remember:
{
  "user_name": "...",          // if user mentioned their name
  "preference": "...",          // if user mentioned a preference  
  "important_fact": "..."       // any other important personal fact
}

Only return facts explicitly stated by the user. Return null if nothing to extract.
Message: {message}
"""
