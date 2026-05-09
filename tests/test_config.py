import unittest

from local_m2_assistant.config import AppConfig


class ConfigTest(unittest.TestCase):
    def test_fixed_models_match_16gb_m2_project(self) -> None:
        config = AppConfig()

        self.assertEqual(config.model, "qwen3:8b")
        self.assertEqual(config.stt_model, "mlx-community/whisper-large-v3-turbo")
        self.assertEqual(config.audio_sample_rate, 16000)
        self.assertEqual(config.num_ctx, 4096)


if __name__ == "__main__":
    unittest.main()
