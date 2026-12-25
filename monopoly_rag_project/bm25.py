"""Единая реализация BM25 для baseline, оценки и RAG-модуля."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOP_K = 5
K1 = 1.5
B = 0.75

QUERY_TRANSLATIONS = {
    "порядок": ["order", "start", "highest"], "ход": ["turn", "play"],
    "свободн": ["unowned", "property"], "собственност": ["property"],
    "покуп": ["buy", "purchase"], "арендн": ["rent"], "плат": ["rent", "pay"],
    "дом": ["house", "houses", "building"], "строительств": ["build", "building"],
    "цветов": ["color"], "набор": ["group"], "отел": ["hotel"],
    "ограничен": ["limit"], "нехватк": ["shortage", "bank", "houses"],
    "залог": ["mortgage", "mortgaged"], "незастроенн": ["unimproved"],
    "выкуп": ["lift", "mortgage"], "налог": ["tax"], "подоходн": ["income", "tax"],
    "шанс": ["chance"], "общественн": ["community", "chest"], "казн": ["chest"],
    "карт": ["card"], "бесплатно": ["free"], "освобод": ["jail"],
    "тюрьм": ["jail"], "пересеч": ["pass", "go"], "дубл": ["doubles"],
    "кубик": ["dice"], "бросок": ["roll"], "продаж": ["sell", "sale"],
    "между": ["player"], "банкрот": ["bankrupt"], "победител": ["last", "wins"],
    "передач": ["turn", "over", "property"], "сумм": ["amount"],
    "штраф": ["fine"], "долг": ["owe", "debt"], "банку": ["bank"],
    "аукцион": ["auction"], "дополнительн": ["extra", "additional"],
    "денег": ["money"], "speed": ["speed"], "die": ["die"],
}


def tokenize(text: str) -> list[str]:
    """Нормализует русские и английские токены лёгким суффиксным срезом."""
    tokens = re.findall(r"[а-яёa-z0-9]+", (text or "").lower())
    result: list[str] = []
    suffixes = (
        "иями", "ями", "ами", "ого", "ему", "ыми", "ими", "ать", "ять", "ить",
        "ться", "ется", "ется", "ого", "его", "ому", "ему", "иях", "ах", "ях",
        "ов", "ев", "ей", "ам", "ям", "ом", "ем", "ы", "и", "а", "я", "е", "у", "ю",
    )
    for token in tokens:
        if len(token) > 5:
            for suffix in suffixes:
                if token.endswith(suffix) and len(token) - len(suffix) >= 4:
                    token = token[:-len(suffix)]
                    break
        result.append(token)
    return result


def query_tokens(text: str) -> list[str]:
    base = tokenize(text)
    expanded = list(base)
    for token in base:
        expanded.extend(QUERY_TRANSLATIONS.get(token, []))
    return expanded


def bm25_search(question: str, records: list[dict[str, Any]], top_k: int = TOP_K) -> list[tuple[int, float]]:
    """Возвращает (индекс записи, BM25-score), только для score > 0."""
    if top_k < 1:
        raise ValueError("top_k должен быть положительным")
    if not records:
        return []
    tokenized = [tokenize(record.get("text", "")) for record in records]
    n_docs = len(tokenized)
    avgdl = sum(len(tokens) for tokens in tokenized) / max(1, n_docs)
    document_frequency: Counter[str] = Counter()
    for tokens in tokenized:
        document_frequency.update(set(tokens))

    q_terms = query_tokens(question)
    scored: list[tuple[int, float]] = []
    for idx, terms in enumerate(tokenized):
        term_frequency = Counter(terms)
        doc_length = len(terms)
        score = 0.0
        for term in q_terms:
            frequency = term_frequency[term]
            if not frequency:
                continue
            idf = math.log(1 + (n_docs - document_frequency[term] + 0.5) /
                           (document_frequency[term] + 0.5))
            denominator = frequency + K1 * (1 - B + B * doc_length / (avgdl or 1))
            score += idf * (frequency * (K1 + 1)) / denominator
        if score > 0:
            scored.append((idx, score))
    return sorted(scored, key=lambda item: item[1], reverse=True)[:top_k]
