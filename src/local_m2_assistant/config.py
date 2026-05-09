"""Application configuration for the local voice assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings fixed for a MacBook M2 with 16 GB unified memory."""

    model: str = "qwen3:8b"
    stt_model: str = "mlx-community/whisper-large-v3-turbo"
    audio_sample_rate: int = _env_int("ASSISTANT_AUDIO_SAMPLE_RATE", 16000)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_timeout_seconds: int = _env_int("OLLAMA_TIMEOUT_SECONDS", 180)
    keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
    num_ctx: int = _env_int("OLLAMA_NUM_CTX", 4096)
    num_predict: int = _env_int("OLLAMA_NUM_PREDICT", 384)
    temperature: float = _env_float("OLLAMA_TEMPERATURE", 0.4)
    top_p: float = _env_float("OLLAMA_TOP_P", 0.9)
    max_history_messages: int = _env_int("ASSISTANT_MAX_HISTORY_MESSAGES", 12)
    system_prompt: str = (
        "You are a private, fully local assistant running on a MacBook M2. "
        "Answer in a voice-friendly way: concise, direct, and easy to speak aloud. "
        "If you are uncertain, say so."
    )

    @property
    def api_chat_url(self) -> str:
        return f"{self.ollama_base_url.rstrip('/')}/api/chat"

    @property
    def api_tags_url(self) -> str:
        return f"{self.ollama_base_url.rstrip('/')}/api/tags"
