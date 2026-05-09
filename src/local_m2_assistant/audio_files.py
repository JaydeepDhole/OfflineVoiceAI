"""Helpers for short-lived audio files used by the Streamlit app."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO


def write_uploaded_audio(uploaded_audio: BinaryIO, suffix: str = ".wav") -> Path:
    """Write Streamlit microphone bytes to a temporary file for STT."""
    getvalue = getattr(uploaded_audio, "getvalue", None)
    audio_bytes = getvalue() if callable(getvalue) else uploaded_audio.read()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
        audio_file.write(audio_bytes)
        return Path(audio_file.name)


def remove_file(path: Path) -> None:
    """Best-effort cleanup for temporary audio files."""
    path.unlink(missing_ok=True)
