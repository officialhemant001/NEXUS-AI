"""
JARVIS AI — Text-to-Speech
============================
High-quality neural voice output using edge-tts (Microsoft neural voices).
Falls back to pyttsx3 for offline operation.

Features:
- Async generation via edge-tts
- Response queue for non-blocking operation
- pyttsx3 offline fallback
- Configurable voice, rate, volume
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
from pathlib import Path
from queue import Queue, Empty

from config.settings import settings

logger = logging.getLogger(__name__)


class TextToSpeech:
    """
    Text-to-speech engine with edge-tts primary and pyttsx3 fallback.

    Usage:
        tts = TextToSpeech()
        await tts.speak("Hello, I am JARVIS.")

    The speak method is async and non-blocking — it queues the speech
    and returns immediately while audio plays in the background.
    """

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str | None] | None = None
        self._speaking = False
        self._engine_type = "edge-tts"
        self._pyttsx_engine = None
        self._worker_task: asyncio.Task | None = None
        self._speech_complete: asyncio.Event | None = None  # Set when TTS finishes

        # Test edge-tts availability
        try:
            import edge_tts
            self._engine_type = "edge-tts"
            logger.info("TTS engine: edge-tts (voice=%s)", settings.tts_voice)
        except ImportError:
            self._init_pyttsx3()

    def _init_pyttsx3(self) -> None:
        """Initialise pyttsx3 as fallback engine."""
        try:
            import pyttsx3
            self._pyttsx_engine = pyttsx3.init()
            self._pyttsx_engine.setProperty("rate", 175)  # Words per minute
            self._pyttsx_engine.setProperty("volume", 1.0)

            # Try to set a better voice
            voices = self._pyttsx_engine.getProperty("voices")
            for voice in voices:
                if "david" in voice.name.lower() or "james" in voice.name.lower():
                    self._pyttsx_engine.setProperty("voice", voice.id)
                    break

            self._engine_type = "pyttsx3"
            logger.info("TTS engine: pyttsx3 (offline fallback)")
        except Exception as e:
            logger.error("Failed to init pyttsx3: %s", e)
            self._engine_type = "none"

    @property
    def queue(self) -> asyncio.Queue[str | None]:
        """Lazy-initialise the asyncio.Queue in the correct event loop context."""
        if self._queue is None:
            self._queue = asyncio.Queue()
        return self._queue

    async def start_worker(self) -> None:
        """Start the background TTS worker task."""
        self._speech_complete = asyncio.Event()
        self._speech_complete.set()  # Initially "complete" (not speaking)
        self._worker_task = asyncio.create_task(self._speech_worker())
        logger.info("TTS worker started.")

    async def stop_worker(self) -> None:
        """Stop the background TTS worker."""
        await self.queue.put(None)  # Sentinel
        if self._worker_task:
            await self._worker_task
        logger.info("TTS worker stopped.")

    async def speak(self, text: str) -> None:
        """
        Queue text for speech output. Non-blocking.

        Args:
            text: Text to speak aloud.
        """
        if not text or not text.strip():
            return
        # Clean text for TTS (remove markdown, special chars)
        clean = self._clean_for_tts(text)
        if self._speech_complete:
            self._speech_complete.clear()  # Mark as "speaking"
        await self.queue.put(clean)
        logger.debug("Queued for TTS: %.60s", clean)

    async def speak_and_wait(self, text: str) -> None:
        """
        Speak text and wait until playback is fully complete.

        This is the primary method for the conversation loop — it ensures
        the microphone is not restarted until TTS finishes.
        """
        if not text or not text.strip():
            return
        clean = self._clean_for_tts(text)
        if self._speech_complete:
            self._speech_complete.clear()
        await self.queue.put(clean)
        # Wait for the worker to finish playing this utterance
        if self._speech_complete:
            await self._speech_complete.wait()

    async def speak_now(self, text: str) -> None:
        """
        Speak text immediately (blocking until done).
        Bypasses the queue — use for critical announcements.
        """
        clean = self._clean_for_tts(text)
        self._speaking = True
        try:
            await self._synthesize(clean)
        finally:
            self._speaking = False
            if self._speech_complete:
                self._speech_complete.set()

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    # ──────────────────────────────────────────────────────────────
    # Internal
    # ──────────────────────────────────────────────────────────────

    async def _speech_worker(self) -> None:
        """Background worker that processes the speech queue."""
        while True:
            text = await self.queue.get()
            if text is None:  # Shutdown sentinel
                break
            self._speaking = True
            try:
                await self._synthesize(text)
            except Exception as e:
                logger.error("TTS synthesis error: %s", e)
            finally:
                self._speaking = False
                if self._speech_complete:
                    self._speech_complete.set()  # Signal that speech is done
                self.queue.task_done()

    async def _synthesize(self, text: str) -> None:
        """Synthesize and play a text string."""
        if self._engine_type == "edge-tts":
            await self._synthesize_edge_tts(text)
        elif self._engine_type == "pyttsx3":
            await self._synthesize_pyttsx3(text)
        else:
            logger.warning("No TTS engine available. Text: %s", text)
            print(f"[JARVIS]: {text}")

    async def _play_mp3_mci(self, path: str) -> bool:
        """Play an MP3 file using Windows MCI (Media Control Interface)."""
        import ctypes
        import sys
        import time
        if sys.platform != "win32":
            return False

        try:
            abs_path = os.path.abspath(path).replace('/', '\\')
            alias = f"jarvis_tts_{int(time.time() * 1000)}"
            
            # Open command
            res = ctypes.windll.winmm.mciSendStringW(f'open "{abs_path}" type mpegvideo alias {alias}', None, 0, 0)
            if res != 0:
                logger.error("MCI open failed with code %d", res)
                return False
                
            # Play command (asynchronous)
            ctypes.windll.winmm.mciSendStringW(f'play {alias}', None, 0, 0)
            
            # Poll status (async-safe!)
            status = ctypes.create_unicode_buffer(128)
            while True:
                ctypes.windll.winmm.mciSendStringW(f'status {alias} mode', status, 128, 0)
                if status.value.strip() != 'playing':
                    break
                await asyncio.sleep(0.05)
                
            # Close command
            ctypes.windll.winmm.mciSendStringW(f'close {alias}', None, 0, 0)
            return True
        except Exception as e:
            logger.error("MCI playback failed: %s", e)
            return False

    async def _synthesize_edge_tts(self, text: str) -> None:
        """Use edge-tts to generate and play audio."""
        try:
            import edge_tts

            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                tmp_path = tmp.name

            try:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=settings.tts_voice,
                    rate=settings.tts_rate,
                    volume=settings.tts_volume,
                )
                await communicate.save(tmp_path)

                played = False
                try:
                    import pygame
                    if not pygame.mixer.get_init():
                        pygame.mixer.init(frequency=22050)

                    pygame.mixer.music.load(tmp_path)
                    pygame.mixer.music.play()

                    # Wait for playback to finish
                    while pygame.mixer.music.get_busy():
                        await asyncio.sleep(0.05)
                    pygame.mixer.music.stop()
                    played = True
                except (ImportError, Exception) as pe:
                    logger.debug("pygame playback failed/unavailable: %s. Trying MCI...", pe)

                if not played:
                    played = await self._play_mp3_mci(tmp_path)

                if not played:
                    raise RuntimeError("All audio playback engines failed.")

            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        except Exception as e:
            logger.warning("edge-tts failed, falling back to pyttsx3: %s", e)
            self._init_pyttsx3()
            await self._synthesize_pyttsx3(text)

    async def _synthesize_pyttsx3(self, text: str) -> None:
        """Use pyttsx3 for offline TTS (runs in thread to not block event loop)."""
        if not self._pyttsx_engine:
            self._init_pyttsx3()

        if self._pyttsx_engine:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None, self._pyttsx3_speak_sync, text
            )

    def _pyttsx3_speak_sync(self, text: str) -> None:
        """Synchronous pyttsx3 speech (run in executor)."""
        try:
            self._pyttsx_engine.say(text)
            self._pyttsx_engine.runAndWait()
        except Exception as e:
            logger.error("pyttsx3 speak failed: %s", e)

    @staticmethod
    def _clean_for_tts(text: str) -> str:
        """Strip markdown and special characters unsuitable for TTS."""
        import re
        # Remove markdown headers
        text = re.sub(r"#{1,6}\s+", "", text)
        # Remove bold/italic
        text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
        # Remove backtick code blocks
        text = re.sub(r"```[\s\S]*?```", "[code block]", text)
        text = re.sub(r"`(.+?)`", r"\1", text)
        # Remove URLs
        text = re.sub(r"https?://\S+", "link", text)
        # Remove bullet points
        text = re.sub(r"^\s*[-•*]\s+", "", text, flags=re.MULTILINE)
        # Collapse multiple spaces/newlines
        text = re.sub(r"\n+", ". ", text)
        text = re.sub(r"\s{2,}", " ", text)
        return text.strip()

    @staticmethod
    async def list_voices() -> list[str]:
        """List all available edge-tts voices."""
        try:
            import edge_tts
            voices = await edge_tts.list_voices()
            return [v["ShortName"] for v in voices if v.get("Locale", "").startswith("en")]
        except Exception:
            return []
