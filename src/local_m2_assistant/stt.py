"""Local speech-to-text with MLX Whisper."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SpeechToTextError(RuntimeError):
    """Raised when local transcription fails."""


def extract_transcript_text(result: Mapping[str, Any]) -> str:
    """Extract and validate transcript text from an MLX Whisper response."""
    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        raise SpeechToTextError("MLX Whisper did not return transcript text.")
    return text.strip()


@dataclass(frozen=True)
class MlxWhisperTranscriber:
    """Thin adapter around mlx-whisper for a fixed local model."""

    model: str

    def transcribe(self, audio_path: Path) -> str:
        if not audio_path.exists():
            raise SpeechToTextError(f"Audio file does not exist: {audio_path}")

        try:
            import mlx_whisper
        except ImportError as exc:
            raise SpeechToTextError(
                "mlx-whisper is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            result = mlx_whisper.transcribe(
                str(audio_path),
                path_or_hf_repo=self.model,
                verbose=False,
            )
        except TypeError:
            result = mlx_whisper.transcribe(str(audio_path), path_or_hf_repo=self.model)
        except Exception as exc:
            raise SpeechToTextError(f"Local transcription failed: {exc}") from exc

        if not isinstance(result, Mapping):
            raise SpeechToTextError("MLX Whisper returned an unexpected response.")
        return extract_transcript_text(result)
