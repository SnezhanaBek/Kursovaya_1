"""Безопасное извлечение итогового текста из ответа Ollama."""
import re


def extract_ollama_answer(message: dict) -> str:
    """Возвращает только итоговый content; поле thinking никогда не выводится."""
    content = message.get("content") or ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    if not content:
        raise RuntimeError(
            "Ollama не вернула итоговый текст в message.content. "
            "Проверьте поддержку параметра think=false выбранной моделью и версией Ollama."
        )
    return content
