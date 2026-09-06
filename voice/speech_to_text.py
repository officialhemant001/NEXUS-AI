"""
JARVIS AI — Speech-to-Text
============================
Real-time speech recognition using faster-whisper (local inference).

Features:
- Continuous microphone streaming with sounddevice
- Voice Activity Detection (VAD) via webrtcvad to skip silence
- Automatic device selection (CUDA if available, else CPU)
- Language detection
- Noise filtering
"""

from __future__ import annotations

import io
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Generator

import numpy as np
import sounddevice as sd
try:
    import webrtcvad
    WEBRTCVAD_AVAILABLE = True
except ImportError:
    WEBRTCVAD_AVAILABLE = False

from config.settings import settings

logger = logging.getLogger(__name__)

# Audio parameters
SAMPLE_RATE = 16000   # Whisper requires 16kHz
CHANNELS = 1
FRAME_DURATION_MS = 30  # VAD frame size: 10, 20, or 30 ms
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # samples per frame
SILENCE_TIMEOUT_SEC = 1.5   # Stop recording after 1.5s of silence
MAX_RECORDING_SEC = 30      # Max utterance length


@dataclass
class TranscriptionResult:
    """Result from a single transcription."""
    text: str
    language: str
    confidence: float
    duration_sec: float


class SpeechToText:
    """
    Whisper-based local speech-to-text with VAD.

    Usage:
        stt = SpeechToText()
        result = stt.listen_and_transcribe()
        print(result.text)
    """

    def __init__(self) -> None:
        self._model = None
        if WEBRTCVAD_AVAILABLE:
            self._vad = webrtcvad.Vad(2)  # Aggressiveness 0-3 (2 = moderate)
        else:
            self._vad = None
        self._audio_queue: queue.Queue[bytes] = queue.Queue()
        self._is_listening = False
        self._cancel_requested = False
        logger.info(
            "SpeechToText initialising. Model=%s, Device=%s",
            settings.whisper_model_size,
            settings.whisper_device,
        )
        self._load_model()

    def _load_model(self) -> None:
        """Load the faster-whisper model (lazy, cached after first load)."""
        try:
            from faster_whisper import WhisperModel

            device = settings.whisper_device
            if device == "auto":
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            from pathlib import Path
            model_dir = Path(__file__).resolve().parent.parent / "data" / "models"
            model_dir.mkdir(parents=True, exist_ok=True)

            self._model = WhisperModel(
                settings.whisper_model_size,
                device=device,
                compute_type=settings.whisper_compute_type,
                download_root=str(model_dir),
            )
            logger.info("Whisper model loaded on device: %s (cache: %s)", device, model_dir)
        except Exception as e:
            logger.error("Failed to load Whisper model: %s", e)
            raise RuntimeError(f"Could not load Whisper model: {e}") from e

    @property
    def is_listening(self) -> bool:
        """Whether the microphone is currently active and capturing."""
        return self._is_listening

    def cancel_listening(self) -> None:
        """Request cancellation of the current listen_and_transcribe call.

        Safe to call from any thread. The listening loop will break on
        its next iteration and return None.
        """
        self._cancel_requested = True
        logger.debug("Listening cancellation requested.")

    def listen_and_transcribe(
        self, timeout: float = 10.0, max_retries: int = 3
    ) -> TranscriptionResult | None:
        """
        Listen to the microphone until speech ends, then transcribe.

        Args:
            timeout: Maximum seconds to wait for speech to start.
            max_retries: Number of times to retry on microphone errors.

        Returns:
            TranscriptionResult, or None if no speech detected.
        """
        self._cancel_requested = False

        for attempt in range(1, max_retries + 1):
            try:
                logger.info("Listening for speech... (attempt %d/%d)", attempt, max_retries)
                self._is_listening = True
                audio_frames = self._capture_speech(timeout=timeout)
                self._is_listening = False

                if self._cancel_requested:
                    logger.debug("Listening was cancelled.")
                    return None

                if not audio_frames:
                    logger.debug("No speech detected.")
                    return None

                return self._transcribe(audio_frames)

            except Exception as e:
                self._is_listening = False
                logger.error(
                    "Microphone error (attempt %d/%d): %s",
                    attempt, max_retries, e,
                )
                if attempt < max_retries:
                    backoff = 0.5 * attempt
                    logger.info("Retrying in %.1fs...", backoff)
                    time.sleep(backoff)
                else:
                    logger.error(
                        "All %d microphone attempts failed. Giving up.",
                        max_retries,
                    )
                    return None

        return None  # Should not reach here, but just in case

    def _capture_speech(self, timeout: float = 10.0) -> list[bytes]:
        """
        Capture audio frames containing speech using VAD.

        Returns a list of raw PCM audio frames (bytes) or empty list.
        """
        audio_frames: list[bytes] = []
        silent_frames = 0
        speech_started = False
        max_silent_frames = int(SILENCE_TIMEOUT_SEC * 1000 / FRAME_DURATION_MS)
        max_total_frames = int(MAX_RECORDING_SEC * 1000 / FRAME_DURATION_MS)

        raw_buffer: bytes = b""
        start_time = time.time()

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=FRAME_SIZE,
        ) as stream:
            while True:
                elapsed = time.time() - start_time

                # Timeout waiting for speech start
                if not speech_started and elapsed > timeout:
                    logger.debug("Speech timeout after %.1fs", elapsed)
                    break

                # Check for cancellation
                if self._cancel_requested:
                    break

                # Max recording limit
                if len(audio_frames) > max_total_frames:
                    logger.debug("Max recording length reached.")
                    break

                # Read audio block
                audio_chunk, _ = stream.read(FRAME_SIZE)
                frame_bytes = audio_chunk.tobytes()

                # VAD check
                try:
                    if self._vad is not None:
                        is_speech = self._vad.is_speech(frame_bytes, SAMPLE_RATE)
                    else:
                        # Fallback energy-based VAD
                        audio_data = np.frombuffer(frame_bytes, dtype=np.int16)
                        energy = np.sqrt(np.mean(audio_data.astype(np.float32)**2))
                        is_speech = energy > 500
                except Exception:
                    is_speech = True  # Assume speech if VAD fails

                if is_speech:
                    speech_started = True
                    silent_frames = 0
                    audio_frames.append(frame_bytes)
                elif speech_started:
                    # Count silence after speech started
                    silent_frames += 1
                    audio_frames.append(frame_bytes)  # Include trailing silence
                    if silent_frames >= max_silent_frames:
                        logger.debug(
                            "Speech ended after %.1f seconds.",
                            len(audio_frames) * FRAME_DURATION_MS / 1000,
                        )
                        break

        return audio_frames

    def _transcribe(self, audio_frames: list[bytes]) -> TranscriptionResult:
        """
        Transcribe captured audio frames using Whisper.
        """
        start = time.time()

        # Convert bytes → numpy float32 array (Whisper's expected format)
        audio_bytes = b"".join(audio_frames)
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
        audio_array /= 32768.0  # Normalize to [-1, 1]

        try:
            segments, info = self._model.transcribe(
                audio_array,
                language=settings.whisper_language if settings.whisper_language != "auto" else None,
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )

            text_parts = [segment.text.strip() for segment in segments]
            full_text = " ".join(text_parts).strip()
            duration = time.time() - start

            result = TranscriptionResult(
                text=full_text,
                language=info.language,
                confidence=info.language_probability,
                duration_sec=duration,
            )

            if full_text:
                logger.info(
                    "Transcribed in %.2fs: '%s' (lang=%s, conf=%.2f)",
                    duration, full_text, info.language, info.language_probability,
                )
            return result

        except Exception as e:
            logger.error("Transcription failed: %s", e)
            return TranscriptionResult(text="", language="en", confidence=0.0, duration_sec=0.0)

    def quick_transcribe(self, audio_array: np.ndarray) -> str:
        """
        Transcribe a pre-captured numpy audio array.
        Useful for wake word detection callbacks.
        """
        try:
            segments, _ = self._model.transcribe(
                audio_array,
                language=settings.whisper_language,
                beam_size=1,  # Fast mode
                vad_filter=False,
            )
            return " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as e:
            logger.error("Quick transcription failed: %s", e)
            return ""

    @staticmethod
    def list_microphones() -> list[dict]:
        """List available audio input devices."""
        devices = []
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0:
                devices.append({"id": i, "name": dev["name"]})
        return devices
