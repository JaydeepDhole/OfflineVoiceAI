from __future__ import annotations

import streamlit as st

from local_m2_assistant.audio_files import remove_file, write_uploaded_audio
from local_m2_assistant.chat_service import build_chat_messages
from local_m2_assistant.config import AppConfig
from local_m2_assistant.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
)
from local_m2_assistant.stt import MlxWhisperTranscriber, SpeechToTextError
from local_m2_assistant.tts import MacOSTextToSpeech, TextToSpeechError


@st.cache_resource
def get_config() -> AppConfig:
    return AppConfig()


@st.cache_resource
def get_client(config: AppConfig) -> OllamaClient:
    return OllamaClient(config)


@st.cache_resource
def get_transcriber(config: AppConfig) -> MlxWhisperTranscriber:
    return MlxWhisperTranscriber(config.stt_model)


@st.cache_resource
def get_tts() -> MacOSTextToSpeech:
    return MacOSTextToSpeech()


def initialize_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sidebar(config: AppConfig, client: OllamaClient, tts: MacOSTextToSpeech) -> None:
    st.sidebar.header("Local Runtime")
    st.sidebar.write(f"LLM: `{config.model}`")
    st.sidebar.write(f"STT: `{config.stt_model}`")
    st.sidebar.write(f"Ollama: `{config.ollama_base_url}`")

    if st.sidebar.button("Check Ollama model"):
        try:
            if client.model_is_available():
                st.sidebar.success("Model is available locally.")
            else:
                st.sidebar.error(f"Model is missing. Run: `ollama pull {config.model}`")
        except OllamaConnectionError as exc:
            st.sidebar.error(str(exc))

    if st.sidebar.button("Check local speech"):
        try:
            audio = tts.synthesize("Local speech output is working.")
            st.sidebar.audio(audio, format="audio/wav")
        except TextToSpeechError as exc:
            st.sidebar.error(str(exc))

    if st.sidebar.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


def render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def ask_assistant(client: OllamaClient, transcript: str) -> str:
    request_messages = build_chat_messages(
        system_prompt=client.config.system_prompt,
        history=st.session_state.messages[:-1],
        user_prompt=transcript,
        max_history_messages=client.config.max_history_messages,
    )

    with st.chat_message("assistant"):
        try:
            response = st.write_stream(client.stream_chat(request_messages))
        except (OllamaConnectionError, OllamaResponseError) as exc:
            response = f"Local runtime error: {exc}"
            st.error(response)
    return str(response)


def main() -> None:
    st.set_page_config(page_title="Local M2 Voice Assistant", layout="centered")
    initialize_state()

    config = get_config()
    client = get_client(config)
    transcriber = get_transcriber(config)
    tts = get_tts()

    st.title("Local M2 Voice Assistant")
    render_sidebar(config, client, tts)
    render_history()

    uploaded_audio = st.audio_input(
        "Voice input",
        sample_rate=config.audio_sample_rate,
    )

    if not uploaded_audio:
        return

    st.audio(uploaded_audio, format="audio/wav")

    if not st.button("Send voice message", type="primary"):
        return

    audio_path = write_uploaded_audio(uploaded_audio)
    try:
        with st.spinner("Transcribing locally..."):
            transcript = transcriber.transcribe(audio_path)
    except SpeechToTextError as exc:
        st.error(str(exc))
        return
    finally:
        remove_file(audio_path)

    st.session_state.messages.append({"role": "user", "content": transcript})
    with st.chat_message("user"):
        st.markdown(transcript)

    response = ask_assistant(client, transcript)
    st.session_state.messages.append({"role": "assistant", "content": response})

    try:
        with st.spinner("Generating local speech..."):
            response_audio = tts.synthesize(response)
        st.audio(response_audio, format="audio/wav", autoplay=True)
    except TextToSpeechError as exc:
        st.warning(f"Text response is ready, but speech synthesis failed: {exc}")


if __name__ == "__main__":
    main()
