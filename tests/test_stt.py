import unittest

from local_m2_assistant.stt import SpeechToTextError, extract_transcript_text


class SttTest(unittest.TestCase):
    def test_extract_transcript_text_strips_result(self) -> None:
        self.assertEqual(extract_transcript_text({"text": " hello local audio "}), "hello local audio")

    def test_extract_transcript_text_rejects_empty_result(self) -> None:
        with self.assertRaisesRegex(SpeechToTextError, "transcript text"):
            extract_transcript_text({"text": " "})


if __name__ == "__main__":
    unittest.main()
