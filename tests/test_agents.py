"""
Tests for JARVIS AI Agents.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ──────────────────────────────────────────────────────────────────────────────
# File Agent Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def file_agent():
    from agents.file_agent import FileAgent
    with tempfile.TemporaryDirectory() as tmpdir:
        agent = FileAgent(workspace=Path(tmpdir))
        yield agent


@pytest.mark.asyncio
async def test_file_agent_create_and_read(file_agent):
    """Test creating and reading a file."""
    result = await file_agent.create_file("test.txt", "Hello, JARVIS!")
    assert "created" in result.lower()

    content = await file_agent.read_file("test.txt")
    assert "Hello, JARVIS!" in content


@pytest.mark.asyncio
async def test_file_agent_create_folder(file_agent):
    """Test folder creation."""
    result = await file_agent.create_folder("my_folder")
    assert "created" in result.lower()
    assert (file_agent.workspace / "my_folder").is_dir()


@pytest.mark.asyncio
async def test_file_agent_list_directory(file_agent):
    """Test directory listing."""
    await file_agent.create_file("alpha.txt", "content a")
    await file_agent.create_file("beta.txt", "content b")
    listing = await file_agent.list_directory(".")
    assert "alpha.txt" in listing
    assert "beta.txt" in listing


@pytest.mark.asyncio
async def test_file_agent_read_nonexistent(file_agent):
    """Test reading a non-existent file returns error message."""
    result = await file_agent.read_file("does_not_exist.txt")
    assert "not found" in result.lower()


@pytest.mark.asyncio
async def test_file_agent_delete_file(file_agent):
    """Test file deletion."""
    await file_agent.create_file("to_delete.txt", "bye")
    result = await file_agent.delete_file("to_delete.txt")
    assert "deleted" in result.lower()
    assert not (file_agent.workspace / "to_delete.txt").exists()


@pytest.mark.asyncio
async def test_file_agent_copy_file(file_agent):
    """Test file copying."""
    await file_agent.create_file("original.txt", "content")
    result = await file_agent.copy_file("original.txt", "copy.txt")
    assert "copied" in result.lower()
    assert (file_agent.workspace / "copy.txt").exists()


# ──────────────────────────────────────────────────────────────────────────────
# PC Agent Tests (mocked system calls)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def pc_agent():
    from agents.pc_agent import PCAgent
    with tempfile.TemporaryDirectory() as tmpdir:
        with patch("agents.pc_agent.settings") as mock_settings:
            mock_settings.screenshot_dir = Path(tmpdir)
            mock_settings.pyautogui_pause = 0.1
            agent = PCAgent()
            yield agent


@pytest.mark.asyncio
async def test_pc_agent_system_info(pc_agent):
    """Test system info retrieval."""
    info = await pc_agent.get_system_info()
    assert "CPU" in info
    assert "RAM" in info
    assert "Disk" in info


@pytest.mark.asyncio
async def test_pc_agent_list_running_apps(pc_agent):
    """Test listing running processes."""
    result = await pc_agent.list_running_apps()
    assert "Running applications" in result
    # Should list at least the test process itself
    assert len(result) > 20


@pytest.mark.asyncio
async def test_pc_agent_screenshot(pc_agent, tmp_path):
    """Test screenshot capture."""
    with patch("agents.pc_agent.pyautogui.screenshot") as mock_shot:
        mock_shot.return_value = MagicMock()
        with patch("agents.pc_agent.settings") as mock_settings:
            mock_settings.screenshot_dir = tmp_path
            result = await pc_agent.take_screenshot()
            # Screenshot was attempted
            assert "screenshot" in result.lower()


# ──────────────────────────────────────────────────────────────────────────────
# Search Agent Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def search_agent():
    from agents.search_agent import SearchAgent
    return SearchAgent()


@pytest.mark.asyncio
async def test_search_agent_format_results(search_agent):
    """Test result formatting."""
    from agents.search_agent import SearchAgent
    results = [
        {"title": "Python.org", "href": "https://python.org", "body": "Python is a language"},
        {"title": "Real Python", "href": "https://realpython.com", "body": "Tutorials"},
    ]
    formatted = SearchAgent._format_results("Python", results)
    assert "Python.org" in formatted
    assert "python.org" in formatted.lower()


@pytest.mark.asyncio
async def test_search_agent_empty_query(search_agent):
    """Test empty query handling."""
    result = await search_agent.search("")
    assert "No search query" in result


# ──────────────────────────────────────────────────────────────────────────────
# Security Tests
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def permission_manager():
    from security.permissions import PermissionManager
    return PermissionManager(confirmation_callback=AsyncMock(return_value=True))


@pytest.mark.asyncio
async def test_permission_blocks_dangerous_command(permission_manager):
    """Test that dangerous commands are blocked."""
    result = await permission_manager.check_shell_command("format C:")
    assert result is False


@pytest.mark.asyncio
async def test_permission_allows_safe_command(permission_manager):
    """Test that safe commands are allowed."""
    result = await permission_manager.check_shell_command("echo hello")
    assert result is True


@pytest.mark.asyncio
async def test_permission_blocks_system_path(permission_manager):
    """Test that system paths are blocked."""
    result = await permission_manager.check_file_path("C:\\Windows\\System32\\test.txt")
    assert result is False


def test_permission_rate_limit(permission_manager):
    """Test rate limiting."""
    # First call should pass
    assert permission_manager.check_rate_limit("test_action", min_interval_sec=1.0) is True
    # Immediate second call should be rate-limited
    assert permission_manager.check_rate_limit("test_action", min_interval_sec=1.0) is False
