"""
JARVIS AI — Configuration Settings
====================================
Loads and validates all environment variables using pydantic-settings.
All modules import from this single source of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── DeepSeek / LLM ───────────────────────────────────────────
    deepseek_api_key: str = Field(..., description="DeepSeek API secret key")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="DeepSeek API base URL",
    )
    deepseek_model: str = Field(
        default="deepseek-chat",
        description="DeepSeek model identifier",
    )
    deepseek_max_tokens: int = Field(default=4096, ge=256, le=32768)
    deepseek_temperature: float = Field(default=0.7, ge=0.0, le=2.0)

    # ── Picovoice Wake Word ───────────────────────────────────────
    picovoice_access_key: str = Field(
        default="",
        description="Picovoice Porcupine access key (optional, uses fallback if empty)",
    )
    wake_word: str = Field(default="jarvis")

    # ── Validators ────────────────────────────────────────────────
    @field_validator("picovoice_access_key", mode="before")
    @classmethod
    def reject_placeholder_key(cls, v: str) -> str:
        """Return empty string if the value is still the template placeholder."""
        placeholder_markers = (
            "your-picovoice-access-key-here",
            "your_picovoice_access_key",
            "placeholder",
            "change_me",
            "<your",
        )
        if isinstance(v, str) and any(m in v.lower() for m in placeholder_markers):
            return ""
        return v

    # ── Whisper STT ───────────────────────────────────────────────
    whisper_model_size: Literal["tiny", "base", "small", "medium", "large-v3"] = Field(
        default="base"
    )
    whisper_device: Literal["cpu", "cuda", "auto"] = Field(default="auto")
    whisper_language: str = Field(default="en")

    # ── TTS ───────────────────────────────────────────────────────
    tts_voice: str = Field(default="en-US-GuyNeural")
    tts_rate: str = Field(default="+10%")
    tts_volume: str = Field(default="+0%")
    tts_fallback: str = Field(default="pyttsx3")

    # ── Memory ────────────────────────────────────────────────────
    sqlite_db_path: Path = Field(default=Path("./data/jarvis.db"))
    chroma_persist_dir: Path = Field(default=Path("./data/chroma"))
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    max_context_turns: int = Field(default=20, ge=5, le=100)

    # ── Logging ───────────────────────────────────────────────────
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO"
    )
    log_dir: Path = Field(default=Path("./logs"))

    # ── Security ──────────────────────────────────────────────────
    require_confirmation: bool = Field(default=True)
    blocked_commands: list[str] | str = Field(
        default=[
            "rm -rf",
            "format",
            "del /f /s /q",
            "shutdown /f",
            "rmdir /s /q",
            "rd /s /q",
        ]
    )

    # ── Automation ────────────────────────────────────────────────
    pyautogui_pause: float = Field(default=0.5, ge=0.0, le=5.0)
    screenshot_dir: Path = Field(default=Path("./screenshots"))

    # ── Other Validators ──────────────────────────────────────────
    @field_validator("blocked_commands", mode="before")
    @classmethod
    def parse_blocked_commands(cls, v: str | list[str]) -> list[str]:
        """Accept comma-separated string or list."""
        if isinstance(v, str):
            return [cmd.strip() for cmd in v.split(",") if cmd.strip()]
        return v

    @field_validator("sqlite_db_path")
    @classmethod
    def ensure_db_parent_exists(cls, v: Path) -> Path:
        """Create parent directory for the database file if it doesn't exist."""
        v.parent.mkdir(parents=True, exist_ok=True)
        return v

    @field_validator("chroma_persist_dir", "log_dir", "screenshot_dir")
    @classmethod
    def ensure_directory_exists(cls, v: Path) -> Path:
        """Create directories if they don't exist."""
        v.mkdir(parents=True, exist_ok=True)
        return v

    @property
    def whisper_compute_type(self) -> str:
        """Optimal compute type based on device."""
        if self.whisper_device == "cuda":
            return "float16"
        return "int8"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached singleton Settings instance.

    Usage:
        from config.settings import get_settings
        settings = get_settings()
    """
    return Settings()


# Convenience alias
settings = get_settings()
