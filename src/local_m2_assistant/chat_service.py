"""Conversation helpers used by the Streamlit application."""

from __future__ import annotations

from collections.abc import Sequence

Message = dict[str, str]

VALID_ROLES = {"system", "user", "assistant"}


def validate_message(message: Message) -> None:
    role = message.get("role")
    content = message.get("content")
    if role not in VALID_ROLES:
        raise ValueError(f"Unsupported message role: {role!r}")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message content must be a non-empty string")


def trim_history(history: Sequence[Message], max_messages: int) -> list[Message]:
    if max_messages < 1:
        raise ValueError("max_messages must be at least 1")

    cleaned: list[Message] = []
    for message in history:
        validate_message(message)
        if message["role"] != "system":
            cleaned.append({"role": message["role"], "content": message["content"]})

    return cleaned[-max_messages:]


def build_chat_messages(
    *,
    system_prompt: str,
    history: Sequence[Message],
    user_prompt: str,
    max_history_messages: int,
) -> list[Message]:
    if not system_prompt.strip():
        raise ValueError("system_prompt must be non-empty")
    if not user_prompt.strip():
        raise ValueError("user_prompt must be non-empty")

    messages = [{"role": "system", "content": system_prompt.strip()}]
    messages.extend(trim_history(history, max_history_messages))
    messages.append({"role": "user", "content": user_prompt.strip()})
    return messages
