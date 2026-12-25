"""Детерминированная сегментация текста внутри каждой страницы PDF."""
from __future__ import annotations

import re

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250


def split_page_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Разбивает страницу на окна, по возможности сохраняя границы строк.

    Между соседними окнами сохраняется ровно ``overlap`` символов. Страницы
    обрабатываются вызывающим кодом независимо, поэтому текст соседних PDF-
    страниц никогда не объединяется.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size должен быть положительным")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap должен быть неотрицательным и меньше chunk_size")

    parts = [part.strip() for part in re.split(r"\n\s*\n|\n", text or "") if part.strip()]
    normalized = "\n".join(parts)
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    min_window = max(1, chunk_size // 2)
    while start < len(normalized):
        max_end = min(len(normalized), start + chunk_size)
        end = max_end
        if max_end < len(normalized):
            # Предпочитаем границу строки, если она не слишком близко к началу окна.
            line_break = normalized.rfind("\n", start + min_window, max_end)
            if line_break > start:
                end = line_break
        if end <= start:
            end = max_end
        chunk = normalized[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end == len(normalized):
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks
