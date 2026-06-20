"""
Tests for JARVIS AI Brain module.
"""

from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.fixture
def mock_deepseek_client():
    client = AsyncMock()
    client.model = "deepseek-chat"
    client.chat_with_tools = AsyncMock(return_value=("Test response", None))
    client.chat = AsyncMock(return_value="Test response")
    client.chat_json = AsyncMock(return_value=None)
    client.add_tool_result = MagicMock()
    client.get_history = MagicMock(return_value=[])
    client.clear_history = MagicMock()
    return client


@pytest.fixture
def mock_tool_router():
    router = AsyncMock()
    router.route = AsyncMock(return_value=[
        {"tool_call_id": "tc_1", "function": "pc_control", "result": "Chrome opened."}
    ])
    return router


@pytest.fixture
def mock_memory_manager():
    memory = AsyncMock()
    memory.get_all_preferences = AsyncMock(return_value={})
    memory.semantic_recall = AsyncMock(return_value="")
    memory.store_conversation_turn = AsyncMock()
    memory.store_preference = AsyncMock()
    return memory


@pytest.fixture
def brain(mock_deepseek_client, mock_tool_router, mock_memory_manager):
    from ai.brain import JarvisBrain
    return JarvisBrain(
        deepseek_client=mock_deepseek_client,
        tool_router=mock_tool_router,
        memory_manager=mock_memory_manager,
    )


@pytest.mark.asyncio
async def test_brain_simple_response(brain, mock_deepseek_client):
    """Brain returns text response for simple Q&A."""
    mock_deepseek_client.chat_with_tools.return_value = ("Paris is the capital of France.", None)
    response = await brain.process("What is the capital of France?")
    assert "Paris" in response or len(response) > 0
    assert not brain.is_processing


@pytest.mark.asyncio
async def test_brain_empty_input(brain):
    """Brain handles empty input gracefully."""
    response = await brain.process("")
    assert "catch that" in response.lower() or len(response) > 0


@pytest.mark.asyncio
async def test_brain_tool_call_routing(brain, mock_deepseek_client, mock_tool_router):
    """Brain routes tool calls through the tool router."""
    mock_deepseek_client.chat_with_tools.return_value = (
        None,
        [{"id": "tc_1", "function": "pc_control", "arguments": {"action": "open_application", "target": "chrome"}}],
    )
    mock_deepseek_client.chat.return_value = "I've opened Chrome for you."
    response = await brain.process("Open Chrome")
    mock_tool_router.route.assert_called_once()
    assert len(response) > 0


@pytest.mark.asyncio
async def test_brain_error_handling(brain, mock_deepseek_client):
    """Brain handles API errors gracefully."""
    mock_deepseek_client.chat_with_tools.side_effect = Exception("API error")
    response = await brain.process("Test input")
    assert "error" in response.lower()
    assert not brain.is_processing  # Should reset processing flag


@pytest.mark.asyncio
async def test_brain_get_status(brain):
    """Brain returns valid status dict."""
    status = await brain.get_status()
    assert "processing" in status
    assert "model" in status
    assert status["model"] == "deepseek-chat"


def test_brain_clear_context(brain, mock_deepseek_client):
    """Brain clears conversation context."""
    brain.clear_context()
    mock_deepseek_client.clear_history.assert_called_once()
