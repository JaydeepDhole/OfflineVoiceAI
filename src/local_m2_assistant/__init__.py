"""Local M2 Voice Assistant package."""

from local_m2_assistant.config import AppConfig
from local_m2_assistant.ollama_client import OllamaClient
from local_m2_assistant.stt import MlxWhisperTranscriber
from local_m2_assistant.tts import MacOSTextToSpeech

__all__ = ["AppConfig", "MacOSTextToSpeech", "MlxWhisperTranscriber", "OllamaClient"]

__version__ = "0.1.0"
