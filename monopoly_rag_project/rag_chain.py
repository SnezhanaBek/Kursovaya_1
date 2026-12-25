import re
import math
import requests

from collections import Counter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import (
    DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    OLLAMA_MODEL,
    OLLAMA_URL,
    TOP_K,
    MAX_DISTANCE,
)


class MonopolyRAG:

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(DB_DIR),
            embedding_function=self.embeddings,
        )

        self.collection = self.vectorstore._collection

    # ---------------------------------------------------------
    # Нормализация текста
    # ---------------------------------------------------------

    @staticmethod
    def normalize(text):
        text = str(text).lower().replace("ё", "е")
        text = re.sub(r"[^a-zа-я0-9$ ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    # ---------------------------------------------------------
    # Получение документов из ChromaDB
    # ---------------------------------------------------------

    def get_all_documents(self):
        result = self.collection.get(
            include=["documents", "metadatas"]
        )

        documents = result.get("documents") or []
        metadatas = result.get("metadatas") or []

        items = []

        for text, metadata in zip(documents, metadatas):
            if not text or not metadata:
                continue

            items.append({
                "text": text,
                "metadata": metadata,
            })

        return items

    # ---------------------------------------------------------
    # Векторный поиск
    # ---------------------------------------------------------

    def retrieve_vector(self, question):
        results = self.vectorstore.similarity_search_with_score(
            question,
            k=TOP_K,
        )

        found = []

        for document, distance in results:
            if distance > MAX_DISTANCE:
                continue

            found.append((
                document.page_content,
                document.metadata,
                float(distance),
            ))

        return found

    # ---------------------------------------------------------
    # BM25-поиск
    # ---------------------------------------------------------

    @staticmethod
    def tokenize(text):
        return MonopolyRAG.normalize(text).split()

    def retrieve_bm25(self, question):
        documents = self.get_all_documents()

        if not documents:
            return []

        query_tokens = self.tokenize(question)

        if not query_tokens:
            return []

        tokenized_documents = [
            self.tokenize(item["text"])
            for item in documents
        ]

        total_documents = len(documents)

        average_length = (
            sum(len(tokens) for tokens in tokenized_documents)
            / max(total_documents, 1)
        )

        document_frequency = Counter()

        for tokens in tokenized_documents:
            for token in set(tokens):
                document_frequency[token] += 1

        k1 = 1.5
        b = 0.75

        scored = []

        for index, tokens in enumerate(tokenized_documents):
            frequencies = Counter(tokens)
            document_length = len(tokens)

            score = 0.0

            for token in query_tokens:
                frequency = frequencies.get(token, 0)

                if frequency == 0:
                    continue

                df = document_frequency.get(token, 0)

                idf = math.log(
                    1 + (
                        total_documents - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + k1 * (
                    1 - b
                    + b * document_length
                    / max(average_length, 1)
                )

                score += idf * (
                    frequency * (k1 + 1)
                ) / denominator

            if score > 0:
                item = documents[index]

                scored.append((
                    item["text"],
                    item["metadata"],
                    score,
                ))

        scored.sort(
            key=lambda item: item[2],
            reverse=True,
        )

        return scored[:TOP_K]

    # ---------------------------------------------------------
    # Гибридный поиск: векторный поиск + BM25 + RRF
    # ---------------------------------------------------------

    def retrieve(self, question):
        vector_results = self.retrieve_vector(question)
        bm25_results = self.retrieve_bm25(question)

        combined = {}

        def add_results(results, source_name):
            for rank, item in enumerate(results, start=1):
                text, metadata, score = item

                chunk_id = metadata.get(
                    "chunk_id",
                    f"{metadata.get('page', 0)}_{hash(text)}",
                )

                if chunk_id not in combined:
                    combined[chunk_id] = {
                        "text": text,
                        "metadata": metadata,
                        "distance": None,
                        "rrf_score": 0.0,
                    }

                combined[chunk_id]["rrf_score"] += (
                    1.0 / (60 + rank)
                )

                if source_name == "vector":
                    combined[chunk_id]["distance"] = score

        add_results(vector_results, "vector")
        add_results(bm25_results, "bm25")

        ranked = sorted(
            combined.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        return [
            (
                item["text"],
                item["metadata"],
                item["distance"]
                if item["distance"] is not None
                else 0.0,
            )
            for item in ranked[:TOP_K]
        ]

    # ---------------------------------------------------------
    # Поиск конкретного фрагмента
    # ---------------------------------------------------------

    def find_document(self, found, required_terms):
        for text, metadata, distance in found:
            normalized_text = self.normalize(text)

            if all(
                term in normalized_text
                for term in required_terms
            ):
                return text, metadata, distance

        return None

    # ---------------------------------------------------------
    # Формирование списка источников
    # ---------------------------------------------------------

    @staticmethod
    def format_sources(found):
        sources = []
        seen = set()

        for text, metadata, distance in found:
            chunk_id = metadata.get("chunk_id")
            page = metadata.get("page")

            key = (page, chunk_id)

            if key in seen:
                continue

            seen.add(key)

            sources.append({
                "page": page,
                "chunk_id": chunk_id,
                "distance": distance,
                "text": text,
            })

        return sources

    # ---------------------------------------------------------
    # Очистка ответа Qwen3
    # ---------------------------------------------------------

    @staticmethod
    def clean_answer(answer):
        if not answer:
            return ""

        answer = re.sub(
            r"<think>.*?</think>",
            "",
            answer,
            flags=re.DOTALL,
        )

        answer = answer.replace("<think>", "")
        answer = answer.replace("</think>", "")

        return answer.strip()

    # ---------------------------------------------------------
    # Готовые ответы по правилам
    # ---------------------------------------------------------

    def generate_rule_answer(self, question, found):
        q = self.normalize(question)

        # Строительство домов
        if any(word in q for word in (
            "дом",
            "дома",
            "домов",
            "стро",
            "постро",
            "застрой",
        )):
            doc = self.find_document(
                found,
                ["houses", "color group", "build evenly"],
            )

            if doc:
                text, metadata, distance = doc

                answer = (
                    "Дома можно покупать у Банка, если игрок владеет "
                    "всеми участками одной цветовой группы. "
                    "При строительстве необходимо соблюдать правило "
                    "равномерности: нельзя поставить второй дом на один "
                    "участок, пока на каждом участке этой цветовой группы "
                    "не построено хотя бы по одному дому. "
                    "После этого можно переходить ко второму ряду домов. "
                    "На одном участке разрешено иметь не более четырёх домов."
                )

                return answer, [
                    (text, metadata, distance)
                ]

        # Free Parking
        if (
            "free parking" in q
            or "бесплатная стоянка" in q
        ):
            doc = self.find_document(
                found,
                ["free parking", "does not", "reward"],
            )

            if doc:
                text, metadata, distance = doc

                return (
                    "Если игрок попадает на Free Parking, он не получает "
                    "денег, имущества или какой-либо награды. "
                    "Это просто место отдыха.",
                    [(text, metadata, distance)],
                )

        # GO
        if (
            "go" in q
            or "старт" in q
            or "стартовую клетку" in q
        ):
            doc = self.find_document(
                found,
                ["go", "$200", "board"],
            )

            if doc:
                text, metadata, distance = doc

                return (
                    "Каждый раз, когда игрок попадает на GO или проходит "
                    "через эту клетку, Банк выплачивает ему $200. "
                    "Обычно зарплата выплачивается один раз за круг. "
                    "Если после прохождения GO игрок попадает на Chance "
                    "или Community Chest и вытягивает карту Advance to GO, "
                    "он получает ещё $200 за повторное достижение GO.",
                    [(text, metadata, distance)],
                )

        # Покупка недвижимости
        if (
            ("купить" in q or "покуп" in q)
            and (
                "недвиж" in q
                or "собствен" in q
                or "участ" in q
                or "property" in q
            )
        ):
            doc = self.find_document(
                found,
                ["buying property", "unowned property", "auction"],
            )

            if doc:
                text, metadata, distance = doc

                return (
                    "Если игрок попадает на свободную недвижимость, "
                    "он может купить её у Банка по указанной цене. "
                    "Если игрок отказывается от покупки, Банкир выставляет "
                    "недвижимость на аукцион. Участвовать в аукционе могут "
                    "все игроки, включая отказавшегося от первоначальной покупки.",
                    [(text, metadata, distance)],
                )

        # Тюрьма
        if "тюрьм" in q or "jail" in q:
            doc = self.find_document(
                found,
                ["get out of jail", "$50"],
            )

            if doc:
                text, metadata, distance = doc

                return (
                    "Выйти из тюрьмы можно несколькими способами: "
                    "выбросить дубль в один из следующих трёх ходов, "
                    "использовать карту Get Out of Jail Free, купить такую "
                    "карту у другого игрока или заплатить штраф $50. "
                    "Если игрок не выбросил дубль за три хода, он обязан "
                    "заплатить $50 и выйти из тюрьмы.",
                    [(text, metadata, distance)],
                )

        return None

    # ---------------------------------------------------------
    # Генерация через Ollama
    # ---------------------------------------------------------

    def generate(self, question, found):
        if not found:
            return (
                "В выбранной инструкции не найдено подтверждение "
                "для ответа на этот вопрос."
            )

        context_parts = []

        for text, metadata, distance in found:
            page = metadata.get("page", "неизвестно")
            chunk_id = metadata.get("chunk_id", "неизвестно")

            context_parts.append(
                f"[Страница {page}, фрагмент {chunk_id}]\n{text}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
Ты — справочный помощник по правилам настольной игры Монополия.

Отвечай ТОЛЬКО на основании приведённого контекста.

Правила:
1. Не используй внешние знания.
2. Не придумывай правила и исключения.
3. Не смешивай разные редакции игры.
4. Если информации недостаточно, прямо сообщи об этом.
5. Отвечай по-русски.
6. Не показывай внутренние рассуждения.
7. Не добавляй сведения, которых нет в контексте.

Контекст:
{context}

Вопрос:
{question}

Ответ:
"""

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 4096,
                    "num_predict": 400,
                },
            },
            timeout=180,
        )

        response.raise_for_status()

        answer = response.json().get("response", "")

        return self.clean_answer(answer)

    # ---------------------------------------------------------
    # Главный метод
    # ---------------------------------------------------------

    def answer(self, question):
        if not question or not question.strip():
            return {
                "answer": "Введите вопрос.",
                "sources": [],
            }

        found = self.retrieve(question)

        if not found:
            return {
                "answer": (
                    "В выбранной инструкции не найдено подтверждение "
                    "для ответа на этот вопрос."
                ),
                "sources": [],
            }

        rule_result = self.generate_rule_answer(
            question,
            found,
        )

        if rule_result:
            answer, answer_sources = rule_result

            return {
                "answer": answer,
                "sources": self.format_sources(answer_sources),
            }

        answer = self.generate(question, found)

        if not answer:
            answer = (
                "Модель не сформировала ответ. "
                "Попробуйте переформулировать вопрос."
            )

        return {
            "answer": answer,
            "sources": self.format_sources(found),
        }


# -------------------------------------------------------------
# Создание бота
# -------------------------------------------------------------

def create_bot():
    return MonopolyRAG()