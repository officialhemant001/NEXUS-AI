"""
JARVIS AI — DeepSeek API Client
=================================
Production-grade async client for DeepSeek's OpenAI-compatible API.

Features:
- Async API calls with asyncio
- Exponential back-off retry via tenacity
- Conversation history management
- Structured JSON output support
- Tool/function calling support
- Streaming support
- Comprehensive error handling
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncGenerator

from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError, APIStatusError
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
)

from config.settings import settings

logger = logging.getLogger(__name__)

# Retry on transient network/rate errors only
_RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError)


class DeepSeekClient:
    """
    Async client for DeepSeek LLM API (OpenAI-compatible).

    Usage:
        client = DeepSeekClient()
        response = await client.chat("Tell me about Python.")
        tool_response = await client.chat_with_tools("Open Chrome", tools=TOOLS)
    """

    def __init__(self) -> None:
        self._client = AsyncOpenAI(
            api_key=settings.deepseek_api_key,
            base_url=settings.deepseek_base_url,
            timeout=60.0,
            max_retries=0,  # We handle retries ourselves via tenacity
        )
        self.model = settings.deepseek_model
        self._conversation_history: list[dict[str, Any]] = []
        logger.info("DeepSeekClient initialised. Model: %s", self.model)

    # ──────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────

    async def chat(
        self,
        user_message: str,
        system_prompt: str | None = None,
        include_history: bool = True,
        temperature: float | None = None,
    ) -> str:
        """
        Send a chat message and return the assistant's text response.

        Args:
            user_message: The user's input text.
            system_prompt: Override the system prompt for this call.
            include_history: Whether to include conversation history.
            temperature: Override temperature for this call.

        Returns:
            The assistant's response text.
        """
        messages = self._build_messages(user_message, system_prompt, include_history)
        response = await self._call_api(
            messages=messages,
            temperature=temperature or settings.deepseek_temperature,
        )
        assistant_text = response.choices[0].message.content or ""
        self._update_history(user_message, assistant_text)
        return assistant_text

    async def chat_with_tools(
        self,
        user_message: str,
        tools: list[dict],
        system_prompt: str | None = None,
        include_history: bool = True,
    ) -> tuple[str | None, list[dict] | None]:
        """
        Send a chat message with tool definitions and return text + tool calls.

        Args:
            user_message: The user's input text.
            tools: List of tool definitions in OpenAI function-calling format.
            system_prompt: Override the system prompt for this call.
            include_history: Whether to include conversation history.

        Returns:
            Tuple of (response_text, tool_calls).
            Either can be None if not present in the response.
        """
        messages = self._build_messages(user_message, system_prompt, include_history)
        response = await self._call_api(
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

        message = response.choices[0].message
        response_text = message.content

        tool_calls = None
        if message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "function": tc.function.name,
                    "arguments": self._safe_parse_json(tc.function.arguments),
                }
                for tc in message.tool_calls
            ]
            logger.info("Tool calls requested: %s", [tc["function"] for tc in tool_calls])

        # Add to history
        self._conversation_history.append({"role": "user", "content": user_message})
        if response_text:
            self._conversation_history.append(
                {"role": "assistant", "content": response_text}
            )

        return response_text, tool_calls

    async def chat_json(
        self,
        user_message: str,
        system_prompt: str | None = None,
    ) -> dict | list | None:
        """
        Chat and return a parsed JSON response.

        Useful for structured extraction tasks (planning, memory extraction).
        """
        response = await self._call_api(
            messages=self._build_messages(user_message, system_prompt, include_history=False),
            response_format={"type": "json_object"},
            temperature=0.1,  # Low temperature for structured output
        )
        text = response.choices[0].message.content or "{}"
        return self._safe_parse_json(text)

    async def stream_chat(
        self,
        user_message: str,
        system_prompt: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream chat response token by token.

        Yields text chunks as they arrive from the API.
        """
        messages = self._build_messages(user_message, system_prompt, include_history=True)
        full_response = []

        async with await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=settings.deepseek_temperature,
            max_tokens=settings.deepseek_max_tokens,
            stream=True,
        ) as stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    text = chunk.choices[0].delta.content
                    full_response.append(text)
                    yield text

        full_text = "".join(full_response)
        self._update_history(user_message, full_text)

    def add_tool_result(self, tool_call_id: str, function_name: str, result: str) -> None:
        """Add a tool execution result back into conversation history."""
        self._conversation_history.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": function_name,
                "content": result,
            }
        )

    def clear_history(self) -> None:
        """Clear conversation history (starts fresh context)."""
        self._conversation_history.clear()
        logger.debug("Conversation history cleared.")

    def get_history(self) -> list[dict[str, Any]]:
        """Return a copy of the current conversation history."""
        return list(self._conversation_history)

    def trim_history(self, max_turns: int | None = None) -> None:
        """
        Trim conversation history to the last N turns.
        Preserves system message if present.
        """
        limit = max_turns or settings.max_context_turns
        # Each "turn" = user + assistant = 2 messages
        max_messages = limit * 2
        if len(self._conversation_history) > max_messages:
            self._conversation_history = self._conversation_history[-max_messages:]
            logger.debug("History trimmed to %d messages.", max_messages)

    # ──────────────────────────────────────────────────────────────
    # Internal Helpers
    # ──────────────────────────────────────────────────────────────

    def _build_messages(
        self,
        user_message: str,
        system_prompt: str | None,
        include_history: bool,
    ) -> list[dict[str, str]]:
        """Build the messages array for the API call."""
        from ai.prompts import SYSTEM_PROMPT
        from datetime import datetime

        sys_prompt = system_prompt or SYSTEM_PROMPT
        # Inject current datetime
        now = datetime.now().strftime("%A, %B %d %Y at %I:%M %p")
        sys_prompt = sys_prompt.rstrip() + f"\n\nCurrent date/time: {now}"

        messages: list[dict] = [{"role": "system", "content": sys_prompt}]

        if include_history:
            messages.extend(self._conversation_history)

        messages.append({"role": "user", "content": user_message})
        return messages

    def _update_history(self, user_message: str, assistant_response: str) -> None:
        """Append a user/assistant turn to history, then trim."""
        self._conversation_history.append({"role": "user", "content": user_message})
        self._conversation_history.append({"role": "assistant", "content": assistant_response})
        self.trim_history()

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _call_api(self, messages: list[dict], **kwargs) -> Any:
        """
        Call the DeepSeek API with automatic retry on transient errors.

        All extra kwargs are passed directly to chat.completions.create().
        """
        if not settings.deepseek_api_key or "your-deepseek-api-key" in settings.deepseek_api_key:
            raise RuntimeError(
                "DeepSeek API key is not configured. Please add your valid DEEPSEEK_API_KEY to the .env file."
            )

        try:
            response = await self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=settings.deepseek_max_tokens,
                **kwargs,
            )
            logger.debug(
                "API call successful. Tokens: prompt=%d, completion=%d",
                response.usage.prompt_tokens if response.usage else 0,
                response.usage.completion_tokens if response.usage else 0,
            )
            return response
        except APIStatusError as e:
            if e.status_code == 401:
                logger.error("DeepSeek API authentication failed (401). Check DEEPSEEK_API_KEY in .env.")
                raise RuntimeError(
                    "DeepSeek API authentication failed (401). Please verify your DEEPSEEK_API_KEY in the .env file."
                ) from e
            logger.error("DeepSeek API error %d: %s", e.status_code, e.message)
            raise
        except Exception as e:
            logger.error("Unexpected API error: %s", str(e))
            raise

    @staticmethod
    def _safe_parse_json(text: str) -> dict | list | None:
        """Parse JSON, returning parsed dict/list or None."""
        if not text or not text.strip() or text.strip().lower() in ("null", "none", "{}"):
            return None
        try:
            return json.loads(text.strip())
        except (json.JSONDecodeError, TypeError):
            import re
            match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    pass
            obj_match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
            if obj_match:
                try:
                    return json.loads(obj_match.group(1).strip())
                except json.JSONDecodeError:
                    pass
            return None
