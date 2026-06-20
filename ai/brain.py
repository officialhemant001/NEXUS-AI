"""
JARVIS AI — Central AI Brain
==============================
The orchestrator that connects all subsystems:
Voice → STT → DeepSeek → Tool Router → TTS

This is the heart of the assistant. It manages:
- Conversation flow
- Tool call execution
- Memory integration
- Response generation
"""

from __future__ import annotations

import asyncio
import logging
from typing import Callable, Awaitable

from ai.deepseek_client import DeepSeekClient
from ai.planner import TaskPlanner
from ai.tool_router import ToolRouter
from ai.prompts import TOOLS, MEMORY_EXTRACTION_PROMPT
from memory.memory_manager import MemoryManager
from config.settings import settings

logger = logging.getLogger(__name__)


class JarvisBrain:
    """
    Central orchestrator for the JARVIS AI system.

    Manages the full request-response cycle:
    1. Receive user text input
    2. Inject relevant memory context
    3. Send to DeepSeek with tool definitions
    4. Execute any requested tool calls
    5. Generate final response
    6. Extract and store any new memories
    7. Return response text

    The brain is stateful — it maintains conversation context
    across turns and integrates with long-term memory.
    """

    def __init__(
        self,
        deepseek_client: DeepSeekClient,
        tool_router: ToolRouter,
        memory_manager: MemoryManager,
        on_thinking: Callable[[], None] | None = None,
        on_tool_call: Callable[[str, dict], None] | None = None,
    ) -> None:
        self._client = deepseek_client
        self._router = tool_router
        self._memory = memory_manager
        self._planner = TaskPlanner(deepseek_client)

        # Optional callbacks for UI/status updates
        self._on_thinking = on_thinking or (lambda: None)
        self._on_tool_call = on_tool_call or (lambda name, args: None)

        # Track if brain is currently processing
        self._processing = False

        logger.info("JarvisBrain initialised and ready.")

    @property
    def is_processing(self) -> bool:
        return self._processing

    async def process(self, user_input: str) -> str:
        """
        Process a user request end-to-end.

        Args:
            user_input: Transcribed text from the user.

        Returns:
            JARVIS's response text (to be spoken via TTS).
        """
        if not user_input.strip():
            return "I didn't catch that. Could you repeat?"

        self._processing = True
        logger.info("Processing: %s", user_input)

        try:
            # 1. Inject relevant long-term memory into context
            memory_context = await self._build_memory_context(user_input)

            # 2. Augment the user input with memory context if available
            augmented_input = user_input
            if memory_context:
                augmented_input = f"[Memory context: {memory_context}]\n\nUser: {user_input}"
                logger.debug("Memory context injected: %.100s", memory_context)

            # 3. Call DeepSeek with tool definitions
            self._on_thinking()
            response_text, tool_calls = await self._client.chat_with_tools(
                user_message=augmented_input,
                tools=TOOLS,
            )

            # 4. If DeepSeek wants to call tools, execute them
            if tool_calls:
                final_response = await self._execute_tool_calls(
                    tool_calls=tool_calls,
                    user_input=augmented_input,
                    initial_response=response_text,
                )
            else:
                final_response = response_text or "I'm not sure how to respond to that."

            # 5. Extract and persist any new memories from this conversation
            asyncio.create_task(self._extract_and_store_memory(user_input, final_response))

            # 6. Log the interaction
            logger.info("Response: %.200s", final_response)
            return final_response

        except Exception as e:
            logger.error("Brain processing error: %s", str(e), exc_info=True)
            return f"I encountered an error: {str(e)}. Please try again."
        finally:
            self._processing = False

    async def _execute_tool_calls(
        self,
        tool_calls: list[dict],
        user_input: str,
        initial_response: str | None,
    ) -> str:
        """
        Execute tool calls and get a final synthesized response from DeepSeek.

        Handles multi-turn tool execution (DeepSeek → tools → DeepSeek).
        """
        # Notify about tool calls
        for call in tool_calls:
            self._on_tool_call(call["function"], call.get("arguments", {}))

        # Execute tools via router
        tool_results = await self._router.route(tool_calls)

        # Inject tool results back into DeepSeek for final response synthesis
        tool_results_text = self._format_tool_results(tool_results)

        # Add tool results to client's history so DeepSeek can synthesize
        for result in tool_results:
            self._client.add_tool_result(
                tool_call_id=result["tool_call_id"],
                function_name=result["function"],
                result=result["result"],
            )

        # Ask DeepSeek to synthesize a natural response from the tool results
        synthesis_prompt = (
            f"Based on the tool execution results above, provide a clear, "
            f"concise natural language response to the user's request: '{user_input}'"
        )

        final_response = await self._client.chat(
            user_message=synthesis_prompt,
            include_history=True,
        )

        return final_response or tool_results_text

    async def _build_memory_context(self, user_input: str) -> str:
        """
        Query long-term memory for context relevant to the current input.
        Returns a compact string to inject into the prompt.
        """
        try:
            # Get user preferences
            preferences = await self._memory.get_all_preferences()
            pref_text = ""
            if preferences:
                pref_items = [f"{k}: {v}" for k, v in preferences.items()]
                pref_text = "User preferences: " + ", ".join(pref_items)

            # Semantic recall for relevant past context
            semantic_results = await self._memory.semantic_recall(user_input, top_k=3)

            parts = []
            if pref_text:
                parts.append(pref_text)
            if semantic_results and semantic_results != "No relevant memories found.":
                parts.append(f"Relevant past context: {semantic_results}")

            return " | ".join(parts) if parts else ""
        except Exception as e:
            logger.warning("Memory context retrieval failed: %s", e)
            return ""

    async def _extract_and_store_memory(self, user_input: str, response: str) -> None:
        """
        Use DeepSeek to extract memorable facts from the conversation turn
        and persist them to long-term memory.
        """
        try:
            extraction_prompt = MEMORY_EXTRACTION_PROMPT.format(message=user_input)
            extracted = await self._client.chat_json(
                user_message=extraction_prompt,
                system_prompt="You are a memory extraction assistant. Extract personal facts from user messages. Return JSON or null.",
            )

            if extracted and isinstance(extracted, dict):
                for key, value in extracted.items():
                    if value and value != "null" and value is not None:
                        await self._memory.store_preference(key, str(value))
                        logger.info("Memory stored: %s = %s", key, value)

            # Also store the conversation turn in vector memory for semantic recall
            await self._memory.store_conversation_turn(user_input, response)

        except Exception as e:
            logger.warning("Memory extraction failed: %s", e)

    @staticmethod
    def _format_tool_results(tool_results: list[dict]) -> str:
        """Format tool results into a readable string."""
        lines = []
        for result in tool_results:
            func = result.get("function", "unknown")
            res = result.get("result", "")
            lines.append(f"[{func}]: {res}")
        return "\n".join(lines)

    def clear_context(self) -> None:
        """Clear conversation context (new session)."""
        self._client.clear_history()
        logger.info("Conversation context cleared.")

    async def get_status(self) -> dict:
        """Return current brain status for diagnostics."""
        history = self._client.get_history()
        prefs = await self._memory.get_all_preferences()
        return {
            "processing": self._processing,
            "history_turns": len(history) // 2,
            "model": self._client.model,
            "remembered_preferences": len(prefs),
        }
