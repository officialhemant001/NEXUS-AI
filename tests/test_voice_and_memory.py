"""
Unit tests for Voice and Memory subsystems in JARVIS AI.
"""

from __future__ import annotations

import pytest
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from memory.vector_memory import VectorMemory
from voice.wake_word import WakeWordDetector
from ai.deepseek_client import DeepSeekClient


@pytest.mark.asyncio
async def test_vector_memory_fallback_init():
    """Verify VectorMemory initializes properly with fallback DefaultEmbeddingFunction."""
    tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        with patch("config.settings.settings.chroma_persist_dir", Path(tmpdir.name)):
            vm = VectorMemory()
            vm._ensure_initialized()
            assert vm._initialized is True
            assert vm._embedding_fn is not None
            
            # Test adding and searching
            success = await vm.add("User loves coding in Python", {"topic": "code"})
            assert success is True
            
            results = await vm.query("Python programming", top_k=1)
            assert len(results) == 1
            assert "User loves coding in Python" in results[0]["text"]
    finally:
        try:
            tmpdir.cleanup()
        except Exception:
            pass


def test_wake_word_pause_and_resume():
    """Verify WakeWordDetector pause and resume events toggle without errors."""
    callback = MagicMock()
    detector = WakeWordDetector(on_detected=callback)
    
    assert not detector.is_paused
    detector.pause()
    assert detector.is_paused
    detector.resume()
    assert not detector.is_paused


def test_wake_word_whisper_matching():
    """Test wake word variant matching."""
    detector = WakeWordDetector(on_detected=lambda: None)
    
    # Mock whisper model return
    class MockSegment:
        def __init__(self, text):
            self.text = text

    mock_whisper = MagicMock()
    detector._whisper_model = mock_whisper

    import numpy as np
    dummy_frames = [b"\x00\x00" * 480]

    # Exact match
    mock_whisper.transcribe.return_value = ([MockSegment("Jarvis")], None)
    assert detector._whisper_contains_wake_word(dummy_frames, "jarvis", np) is True

    # Punctuation / capitalisation match
    mock_whisper.transcribe.return_value = ([MockSegment("Hey Jarvis!")], None)
    assert detector._whisper_contains_wake_word(dummy_frames, "jarvis", np) is True

    # Phonetic variant match
    mock_whisper.transcribe.return_value = ([MockSegment("javis")], None)
    assert detector._whisper_contains_wake_word(dummy_frames, "jarvis", np) is True

    # Negative match
    mock_whisper.transcribe.return_value = ([MockSegment("hello there")], None)
    assert detector._whisper_contains_wake_word(dummy_frames, "jarvis", np) is False


@pytest.mark.asyncio
async def test_deepseek_placeholder_key_detection():
    """Verify DeepSeekClient raises clear error on placeholder API key."""
    with patch("config.settings.settings.deepseek_api_key", "sk-your-deepseek-api-key-here"):
        client = DeepSeekClient()
        with pytest.raises(RuntimeError, match="DeepSeek API key is not configured"):
            await client.chat("Hello")
