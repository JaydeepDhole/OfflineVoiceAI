import io
import unittest

from local_m2_assistant.audio_files import remove_file, write_uploaded_audio


class AudioFilesTest(unittest.TestCase):
    def test_write_uploaded_audio_persists_bytes(self) -> None:
        path = write_uploaded_audio(io.BytesIO(b"RIFF-test"))
        try:
            self.assertEqual(path.read_bytes(), b"RIFF-test")
            self.assertEqual(path.suffix, ".wav")
        finally:
            remove_file(path)


if __name__ == "__main__":
    unittest.main()
