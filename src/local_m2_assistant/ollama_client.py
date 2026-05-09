"""Small typed client for the local Ollama API."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Callable
from urllib import error, request

from local_m2_assistant.config import AppConfig

Message = dict[str, str]


class OllamaError(RuntimeError):
    """Base error for local Ollama failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an unusable response."""


@dataclass
class OllamaClient:
    config: AppConfig
    urlopen: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if self.urlopen is None:
            self.urlopen = request.urlopen

    def list_models(self) -> list[str]:
        tags_request = request.Request(self.config.api_tags_url, method="GET")
        try:
            with self.urlopen(tags_request, timeout=self.config.ollama_timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OllamaResponseError(_read_error_response(exc.code, body)) from exc
        except (error.URLError, TimeoutError) as exc:
            raise OllamaConnectionError(
                "Cannot reach local Ollama. Start it with: ollama serve"
            ) from exc
        except json.JSONDecodeError as exc:
            raise OllamaResponseError("Ollama returned invalid JSON from /api/tags") from exc

        models = data.get("models", [])
        names = [model.get("name", "") for model in models if isinstance(model, dict)]
        return sorted(name for name in names if name)

    def model_is_available(self) -> bool:
        return self.config.model in self.list_models()

    def stream_chat(self, messages: Sequence[Message]) -> Iterator[str]:
        payload = {
            "model": self.config.model,
            "messages": list(messages),
            "stream": True,
            "think": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "num_ctx": self.config.num_ctx,
                "num_predict": self.config.num_predict,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
            },
        }
        chat_request = request.Request(
            self.config.api_chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self.urlopen(chat_request, timeout=self.config.ollama_timeout_seconds) as response:
                yield from parse_ollama_stream(response)
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise OllamaResponseError(_read_error_response(exc.code, body)) from exc
        except (error.URLError, TimeoutError) as exc:
            raise OllamaConnectionError(
                "Lost connection to local Ollama while generating a response."
            ) from exc


def parse_ollama_stream(lines: Iterable[str | bytes]) -> Iterator[str]:
    for raw_line in lines:
        if not raw_line:
            continue
        line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line

        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OllamaResponseError(f"Ollama returned invalid JSON: {line}") from exc

        if error := data.get("error"):
            raise OllamaResponseError(str(error))

        message = data.get("message", {})
        if not isinstance(message, dict):
            raise OllamaResponseError("Ollama response missing message object")

        content = message.get("content")
        if isinstance(content, str) and content:
            yield content

        if data.get("done") is True:
            break


def _read_error_response(status_code: int, body: str) -> str:
    try:
        data: Any = json.loads(body)
    except ValueError:
        data = {}

    if isinstance(data, dict) and data.get("error"):
        return str(data["error"])

    if status_code == 404:
        return "Ollama model not found locally. Run: ollama pull qwen3:8b"

    return f"Ollama returned HTTP {status_code}"
