import unittest
from response_utils import extract_ollama_answer


class OllamaResponseTests(unittest.TestCase):
    def test_returns_only_content(self):
        message = {"thinking": "служебный текст", "content": "Итоговый ответ."}
        self.assertEqual(extract_ollama_answer(message), "Итоговый ответ.")

    def test_removes_legacy_think_tags(self):
        message = {"content": "<think>служебный текст</think> Ответ по инструкции."}
        self.assertEqual(extract_ollama_answer(message), "Ответ по инструкции.")

    def test_empty_content_does_not_expose_thinking(self):
        message = {"thinking": "не выводить", "content": ""}
        with self.assertRaises(RuntimeError):
            extract_ollama_answer(message)


if __name__ == "__main__":
    unittest.main()
