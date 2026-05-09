import unittest
from pathlib import Path

from local_m2_assistant.tts import (
    MacOSTextToSpeech,
    TextToSpeechError,
    build_afconvert_command,
    build_say_command,
)


class TextToSpeechTest(unittest.TestCase):
    def test_build_say_command_outputs_aiff_file(self) -> None:
        command = build_say_command(Path("/tmp/assistant.aiff"))

        self.assertEqual(command, ["say", "-o", "/tmp/assistant.aiff"])

    def test_build_afconvert_command_outputs_wave_file(self) -> None:
        command = build_afconvert_command(Path("/tmp/assistant.aiff"), Path("/tmp/assistant.wav"))

        self.assertEqual(
            command,
            ["afconvert", "-f", "WAVE", "-d", "LEI16", "/tmp/assistant.aiff", "/tmp/assistant.wav"],
        )

    def test_synthesize_rejects_empty_text(self) -> None:
        with self.assertRaisesRegex(TextToSpeechError, "empty text"):
            MacOSTextToSpeech().synthesize(" ")


if __name__ == "__main__":
    unittest.main()
