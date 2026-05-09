import unittest

from local_m2_assistant.chat_service import build_chat_messages, trim_history


class ChatServiceTest(unittest.TestCase):
    def test_trim_history_keeps_most_recent_non_system_messages(self) -> None:
        history = [
            {"role": "system", "content": "ignore"},
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ]

        self.assertEqual(
            trim_history(history, max_messages=2),
            [
                {"role": "assistant", "content": "two"},
                {"role": "user", "content": "three"},
            ],
        )

    def test_build_chat_messages_adds_system_prompt_and_new_user_prompt(self) -> None:
        messages = build_chat_messages(
            system_prompt="Be useful.",
            history=[{"role": "assistant", "content": "Earlier answer."}],
            user_prompt="New question?",
            max_history_messages=4,
        )

        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be useful."},
                {"role": "assistant", "content": "Earlier answer."},
                {"role": "user", "content": "New question?"},
            ],
        )

    def test_build_chat_messages_rejects_empty_user_prompt(self) -> None:
        with self.assertRaisesRegex(ValueError, "user_prompt"):
            build_chat_messages(
                system_prompt="Be useful.",
                history=[],
                user_prompt=" ",
                max_history_messages=4,
            )


if __name__ == "__main__":
    unittest.main()
