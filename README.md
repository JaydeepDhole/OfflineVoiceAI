# A fully offline voice assistant powered by local LLMs on MacBook

A fully local voice assistant for a MacBook with an Apple M2 chip and 16 GB unified memory.

The project records microphone audio in a Streamlit web app, transcribes it locally with MLX Whisper, sends the transcript to a local Ollama LLM, converts the response to speech with the built-in macOS speech system, and plays the audio response in the browser.

No cloud API is used at runtime.

## Software Stack

| Layer | Selected component |
| --- | --- |
| Client app | Streamlit |
| Microphone input | `st.audio_input` at 16 kHz |
| Speech-to-text | `mlx-whisper` |
| STT model | `mlx-community/whisper-large-v3-turbo` |
| Local LLM runtime | Ollama |
| Local LLM model | `qwen3:8b` |
| Text-to-speech | macOS built-in `say` command |
| TTS format | WAV |

`qwen3:8b` is the fixed model because it is a strong practical fit for 16 GB unified memory while leaving room for Streamlit, MLX Whisper, and local speech synthesis.

## Folder Structure

```text
.
├── app.py
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/
│   └── local_m2_assistant/
│       ├── __init__.py
│       ├── audio_files.py
│       ├── chat_service.py
│       ├── config.py
│       ├── ollama_client.py
│       ├── stt.py
│       └── tts.py
└── tests/
    ├── test_audio_files.py
    ├── test_chat_service.py
    ├── test_config.py
    ├── test_ollama_client.py
    ├── test_stt.py
    └── test_tts.py
```

## Prerequisites

- macOS on Apple Silicon.
- MacBook M2 with 16 GB unified memory.
- Python 3.10 through 3.13.
- Homebrew.
- Microphone permission enabled for the browser used by Streamlit.

## Setup

Install Ollama:

```bash
brew install ollama
```

Start the local Ollama server:

```bash
ollama serve
```

In another terminal, download the fixed local LLM:

```bash
ollama pull qwen3:8b
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the Python project:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The first run of MLX Whisper downloads `mlx-community/whisper-large-v3-turbo` into the local Hugging Face cache. After Ollama and MLX Whisper models are cached, the app can run without network access.

## Run

Keep Ollama running, then start Streamlit:

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

Use the app:

1. Record a message with the microphone widget.
2. Click `Send voice message`.
3. Read the transcript.
4. Watch the local LLM response stream into the chat.
5. Listen to the generated local speech response.

## Local Runtime Checks

Check Ollama from the terminal:

```bash
ollama list
ollama run qwen3:8b "Reply with one short sentence."
```

Check macOS speech:

```bash
say "Local speech output is working."
which afconvert
```

Check Streamlit imports:

```bash
python -c "import streamlit, mlx_whisper; print('imports ok')"
```

## Test

Run the unit tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

The unit tests do not download or run the LLM/STT models. They validate local message assembly, Ollama stream parsing, fixed configuration, temporary audio file handling, transcript extraction, and TTS command construction.

## End-to-End Test

1. Start Ollama:

   ```bash
   ollama serve
   ```

2. Confirm the fixed LLM is installed:

   ```bash
   ollama list | grep qwen3:8b
   ```

3. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

4. Record: `What can you do locally on this Mac?`
5. Confirm a transcript appears.
6. Confirm the assistant response streams.
7. Confirm the response audio plays.
8. Disconnect the network and repeat after models are cached.

## Configuration

The app is intentionally fixed to the selected 16 GB M2 stack in `src/local_m2_assistant/config.py`.

Supported environment variables:

```bash
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_TIMEOUT_SECONDS=180
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_NUM_CTX=4096
export OLLAMA_NUM_PREDICT=384
export OLLAMA_TEMPERATURE=0.4
export OLLAMA_TOP_P=0.9
export ASSISTANT_MAX_HISTORY_MESSAGES=12
export ASSISTANT_AUDIO_SAMPLE_RATE=16000
```

The model names are not environment-configurable by design:

```text
LLM: qwen3:8b
STT: mlx-community/whisper-large-v3-turbo
```

## Troubleshooting

### Ollama is not reachable

Start the local server:

```bash
ollama serve
```

### The LLM model is missing

Install the fixed model:

```bash
ollama pull qwen3:8b
```

### MLX Whisper downloads during first transcription

The first transcription fetches the STT model into the local Hugging Face cache. Keep the network on for the first run, then the model is reused locally.

### Microphone input does not appear

Allow microphone access for your browser in macOS:

```text
System Settings -> Privacy & Security -> Microphone
```

Then reload the Streamlit page.

### Speech synthesis fails

Confirm the built-in macOS command works:

```bash
say "Speech test"
```

### Streamlit port is busy

Run on another local port:

```bash
streamlit run app.py --server.port 8502
```

### Memory pressure is high

Close other memory-heavy apps before starting Ollama and Streamlit. The fixed context length is 4096 tokens to keep memory use predictable on a 16 GB M2.

## Final Output

<img width="1325" height="852" alt="Screenshot" src="https://github.com/user-attachments/assets/1473d7c0-09f9-41ce-ba0b-7ef137e8f873" />

