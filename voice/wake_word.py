"""
JARVIS AI — Wake Word Detection
=================================
Listens continuously for the wake word "Jarvis" to activate the assistant.

Primary: pvporcupine (Picovoice) — real neural keyword spotting, <100ms latency
Fallback: sounddevice + faster-whisper (local, no internet, no PyAudio needed)
Last resort: stdin text input

Usage:
    detector = WakeWordDetector(on_detected=callback)
    detector.start()   # runs in background thread
    detector.stop()
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from config.settings import settings

logger = logging.getLogger(__name__)

# ── Audio constants for the sounddevice fallback ──────────────────────────────
_SAMPLE_RATE = 16000          # Hz — Whisper requires 16 kHz
_FRAME_DURATION_MS = 30       # ms per VAD frame
_FRAME_SIZE = int(_SAMPLE_RATE * _FRAME_DURATION_MS / 1000)  # samples per frame
_ENERGY_THRESHOLD = 400       # RMS below this = silence
_MAX_RECORD_FRAMES = int(3.0 * 1000 / _FRAME_DURATION_MS)    # 3 s max utterance
_SILENCE_FRAMES = int(0.8 * 1000 / _FRAME_DURATION_MS)       # 0.8 s silence → stop

# Response phrases when wake word is detected
WAKE_RESPONSES = [
    "Yes Boss, I am listening.",
]
_response_index = 0


def _next_wake_response() -> str:
    global _response_index
    response = WAKE_RESPONSES[_response_index % len(WAKE_RESPONSES)]
    _response_index += 1
    return response


class WakeWordDetector:
    """
    Detects the wake word "Jarvis" and triggers a callback.

    Engine priority:
      1. Picovoice Porcupine  — if PICOVOICE_ACCESS_KEY is set and valid
      2. sounddevice + faster-whisper — local, no internet, no PyAudio
      3. stdin text input    — last resort when no audio is available
    """

    def __init__(self, on_detected: Callable[[], None]) -> None:
        self._on_detected = on_detected
        self._running = False
        self._paused = threading.Event()   # When SET → paused (skip triggers)
        self._thread: threading.Thread | None = None
        self._whisper_model = None  # lazy-loaded once, shared across restarts

        # Determine which engine to use
        if settings.picovoice_access_key and settings.picovoice_access_key.strip():
            self._engine = "porcupine"
        else:
            self._engine = "sounddevice"

        logger.info("WakeWordDetector using engine: %s", self._engine)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start wake word detection in a background thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="WakeWordDetector", daemon=True
        )
        self._thread.start()
        logger.info("Wake word detector started. Listening for: '%s'", settings.wake_word)

    def stop(self) -> None:
        """Stop the wake word detector."""
        self._running = False
        self._paused.clear()  # Ensure not paused so thread can exit
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("Wake word detector stopped.")

    def pause(self) -> None:
        """Pause wake word detection without stopping the thread.

        The background thread keeps running but skips trigger callbacks.
        This avoids the expensive teardown/reinit cycle.
        """
        self._paused.set()
        logger.info("Wake word detector paused.")

    def resume(self) -> None:
        """Resume wake word detection after a pause."""
        self._paused.clear()
        logger.info("Wake word detector resumed.")

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    # ──────────────────────────────────────────────────────────────────────────
    # Internal dispatch
    # ──────────────────────────────────────────────────────────────────────────

    def _run(self) -> None:
        """Main detection loop (runs in background thread)."""
        if self._engine == "porcupine":
            self._run_porcupine()
        else:
            self._run_sounddevice()

    # ──────────────────────────────────────────────────────────────────────────
    # Engine 1: Picovoice Porcupine
    # ──────────────────────────────────────────────────────────────────────────

    def _run_porcupine(self) -> None:
        """Picovoice Porcupine wake word detection."""
        try:
            import pvporcupine
            from pvrecorder import PvRecorder

            porcupine = pvporcupine.create(
                access_key=settings.picovoice_access_key,
                keywords=[settings.wake_word.lower()],
            )
            recorder = PvRecorder(
                frame_length=porcupine.frame_length, device_index=-1
            )
            recorder.start()
            logger.info(
                "Porcupine listening. Frame length: %d, Sample rate: %d",
                porcupine.frame_length,
                porcupine.sample_rate,
            )

            try:
                while self._running:
                    pcm = recorder.read()
                    if self._paused.is_set():
                        time.sleep(0.05)
                        continue
                    keyword_index = porcupine.process(pcm)
                    if keyword_index >= 0:
                        logger.info("Wake word detected via Porcupine!")
                        self._trigger()
            finally:
                recorder.stop()
                porcupine.delete()

        except Exception as e:
            logger.warning(
                "Porcupine failed: %s. Falling back to sounddevice+whisper.", e
            )
            self._engine = "sounddevice"
            self._run_sounddevice()

    # ──────────────────────────────────────────────────────────────────────────
    # Engine 2: sounddevice + faster-whisper  (local, no PyAudio needed)
    # ──────────────────────────────────────────────────────────────────────────

    def _run_sounddevice(self) -> None:
        """
        Local wake word detection using sounddevice for audio capture and
        faster-whisper (tiny model) for keyword verification.

        No internet connection required.
        No PyAudio / SpeechRecognition dependency.
        """
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as e:
            logger.error(
                "sounddevice/numpy not available (%s). Falling back to text input.", e
            )
            self._run_text_fallback()
            return

        # Load Whisper once — tiny model is ~39 MB and very fast on CPU
        whisper_ok = self._load_whisper()
        wake = settings.wake_word.lower()

        if not whisper_ok:
            logger.warning(
                "faster-whisper unavailable. Using energy-only wake detection "
                "(any loud sound will trigger). For better accuracy install "
                "faster-whisper: pip install faster-whisper"
            )

        logger.info(
            "sounddevice wake detector ready. "
            "Keyword='%s', energy_threshold=%d, whisper=%s",
            wake, _ENERGY_THRESHOLD, whisper_ok,
        )

        try:
            while self._running:
                # Wait while paused (conversation mode active) without holding mic
                if self._paused.is_set():
                    time.sleep(0.05)
                    continue

                try:
                    with sd.InputStream(
                        samplerate=_SAMPLE_RATE,
                        channels=1,
                        dtype="int16",
                        blocksize=_FRAME_SIZE,
                    ) as stream:
                        while self._running and not self._paused.is_set():
                            # ── Step 1: wait for energy spike ────────────────────────
                            frame, _ = stream.read(_FRAME_SIZE)
                            audio_np = frame.flatten().astype("float32")
                            energy = float(np.sqrt(np.mean(audio_np ** 2)))

                            if energy < _ENERGY_THRESHOLD:
                                continue  # silence, keep waiting

                            # ── Step 2: record until silence or max length ────────────
                            frames: list[bytes] = [frame.tobytes()]
                            silent_count = 0

                            while self._running and not self._paused.is_set() and len(frames) < _MAX_RECORD_FRAMES:
                                chunk, _ = stream.read(_FRAME_SIZE)
                                chunk_np = chunk.flatten().astype("float32")
                                chunk_energy = float(np.sqrt(np.mean(chunk_np ** 2)))
                                frames.append(chunk.tobytes())

                                if chunk_energy < _ENERGY_THRESHOLD:
                                    silent_count += 1
                                    if silent_count >= _SILENCE_FRAMES:
                                        break
                                else:
                                    silent_count = 0

                            if not self._running or self._paused.is_set():
                                break

                            # ── Step 3: verify wake word ──────────────────────────────
                            if whisper_ok:
                                detected = self._whisper_contains_wake_word(
                                    frames, wake, np
                                )
                            else:
                                # Energy-only mode: any loud sound triggers
                                detected = True

                            if detected:
                                logger.info("Wake word '%s' detected!", wake)
                                self._trigger()
                except Exception as stream_err:
                    if self._running and not self._paused.is_set():
                        logger.warning("Sounddevice stream error: %s. Retrying...", stream_err)
                        time.sleep(0.5)

        except Exception as e:
            logger.error(
                "sounddevice error: %s. Falling back to text input.", e,
                exc_info=True,
            )
            self._run_text_fallback()

    def _load_whisper(self) -> bool:
        """
        Lazy-load faster-whisper tiny model once.
        Returns True if model loaded successfully.

        Model is cached in <project>/data/models to avoid the HuggingFace
        cache folder (which requires Windows Developer Mode for symlinks).
        """
        if self._whisper_model is not None:
            return True
        try:
            import os
            import warnings

            # Suppress HuggingFace symlinks warning (Windows without Dev Mode)
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            # Suppress unauthenticated-request rate-limit nag
            os.environ.setdefault("HF_HUB_VERBOSITY", "error")

            # Silence any remaining UserWarning from huggingface_hub
            warnings.filterwarnings(
                "ignore",
                message=".*symlinks.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=".*unauthenticated.*",
                category=UserWarning,
            )

            from faster_whisper import WhisperModel
            from pathlib import Path

            # Store model inside the project — avoids HF cache symlink issues
            model_dir = Path(__file__).resolve().parent.parent / "data" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)

            self._whisper_model = WhisperModel(
                "tiny",
                device="cpu",
                compute_type="int8",
                download_root=str(model_dir),
            )
            logger.info(
                "Wake word: faster-whisper tiny model loaded (cache: %s).", model_dir
            )
            return True
        except Exception as e:
            logger.warning("Could not load faster-whisper for wake word: %s", e)
            return False

    def _whisper_contains_wake_word(
        self, frames: list[bytes], wake: str, np
    ) -> bool:
        """Transcribe audio frames and check if wake word is present."""
        try:
            import re
            audio_bytes = b"".join(frames)
            audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype("float32")
            audio_array /= 32768.0  # normalise to [-1, 1]

            segments, _ = self._whisper_model.transcribe(
                audio_array,
                language="en",
                beam_size=1,        # fastest decode
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                without_timestamps=True,
                vad_filter=False,   # we already did VAD above
            )
            raw_text = " ".join(seg.text.strip() for seg in segments).lower()
            clean_text = re.sub(r"[^\w\s]", "", raw_text).strip()

            if clean_text:
                logger.info("Wake-check heard: '%s'", clean_text)

            words = clean_text.split()
            target = wake.lower().strip()

            if target in clean_text or target in words:
                return True

            # Phonetic / acoustic variants for "jarvis"
            if target == "jarvis":
                variants = {
                    "jarvis", "javis", "jarvises", "jarves", "jarvice",
                    "travis", "jahvis", "service", "jarviz", "jar vice", "jar viz",
                    "hey jarvis", "hi jarvis", "ok jarvis",
                }
                if any(v in clean_text for v in variants) or any(w in variants for w in words):
                    return True

            return False

        except Exception as e:
            logger.debug("Whisper wake-check error: %s", e)
            return False

    # ──────────────────────────────────────────────────────────────────────────
    # Engine 3: stdin text fallback
    # ──────────────────────────────────────────────────────────────────────────

    def _run_text_fallback(self) -> None:
        """
        Last-resort fallback: watch stdin for the wake word.
        Used when no audio engine is available.
        """
        logger.warning(
            "Text fallback active. Type '%s' to activate.", settings.wake_word
        )
        while self._running:
            try:
                user_input = input().strip().lower()
                if settings.wake_word.lower() in user_input:
                    self._trigger()
            except (EOFError, KeyboardInterrupt):
                break
            except Exception:
                time.sleep(0.1)

    # ──────────────────────────────────────────────────────────────────────────
    # Trigger
    # ──────────────────────────────────────────────────────────────────────────

    def _trigger(self) -> None:
        """Called when the wake word is detected."""
        response = _next_wake_response()
        logger.info("Wake word triggered. Response: %s", response)
        self._on_detected()
