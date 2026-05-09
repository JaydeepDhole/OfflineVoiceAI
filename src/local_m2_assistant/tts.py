"""Local text-to-speech through the macOS speech system."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


class TextToSpeechError(RuntimeError):
    """Raised when local speech synthesis fails."""


def build_say_command(output_path: Path) -> list[str]:
    """Build the fixed local macOS TTS command that emits AIFF."""
    return ["say", "-o", str(output_path)]


def build_afconvert_command(input_path: Path, output_path: Path) -> list[str]:
    """Build the fixed local conversion command from AIFF to WAV."""
    return ["afconvert", "-f", "WAVE", "-d", "LEI16", str(input_path), str(output_path)]


@dataclass(frozen=True)
class MacOSTextToSpeech:
    """Generate WAV audio bytes using the built-in macOS `say` command."""

    def synthesize(self, text: str) -> bytes:
        clean_text = text.strip()
        if not clean_text:
            raise TextToSpeechError("Cannot synthesize empty text.")

        with tempfile.NamedTemporaryFile(suffix=".aiff", delete=False) as aiff_file:
            aiff_path = Path(aiff_file.name)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_file:
            wav_path = Path(wav_file.name)

        try:
            completed = subprocess.run(
                build_say_command(aiff_path),
                input=clean_text,
                text=True,
                capture_output=True,
                check=False,
            )
            if completed.returncode != 0:
                stderr = completed.stderr.strip() or "macOS say command failed."
                raise TextToSpeechError(stderr)

            converted = subprocess.run(
                build_afconvert_command(aiff_path, wav_path),
                text=True,
                capture_output=True,
                check=False,
            )
            if converted.returncode != 0:
                stderr = converted.stderr.strip() or "macOS afconvert command failed."
                raise TextToSpeechError(stderr)

            return wav_path.read_bytes()
        except FileNotFoundError as exc:
            raise TextToSpeechError("macOS say or afconvert command is not available.") from exc
        finally:
            aiff_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)
