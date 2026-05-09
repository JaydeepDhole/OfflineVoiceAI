import json
import unittest

from local_m2_assistant.config import AppConfig
from local_m2_assistant.ollama_client import (
    OllamaClient,
    OllamaResponseError,
    parse_ollama_stream,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class FakeUrlopen:
    def __init__(self, payload):
        self.payload = payload

    def __call__(self, *_args, **_kwargs):
        return FakeResponse(self.payload)


class OllamaClientTest(unittest.TestCase):
    def test_parse_ollama_stream_yields_content_until_done(self) -> None:
        lines = [
            '{"message":{"content":"Hello"},"done":false}',
            '{"message":{"content":" there"},"done":false}',
            '{"message":{"content":""},"done":true}',
        ]

        self.assertEqual(list(parse_ollama_stream(lines)), ["Hello", " there"])

    def test_parse_ollama_stream_raises_on_error_payload(self) -> None:
        with self.assertRaisesRegex(OllamaResponseError, "model not found"):
            list(parse_ollama_stream(['{"error":"model not found"}']))

    def test_parse_ollama_stream_raises_on_invalid_json(self) -> None:
        with self.assertRaisesRegex(OllamaResponseError, "invalid JSON"):
            list(parse_ollama_stream(["not-json"]))

    def test_list_models_reads_local_ollama_tags(self) -> None:
        client = OllamaClient(
            AppConfig(),
            urlopen=FakeUrlopen({"models": [{"name": "qwen3:8b"}, {"name": "other"}]}),
        )

        self.assertEqual(client.list_models(), ["other", "qwen3:8b"])
        self.assertTrue(client.model_is_available())


if __name__ == "__main__":
    unittest.main()
