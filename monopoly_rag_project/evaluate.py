
import argparse
import csv
from pathlib import Path

from rag_chain import create_bot


DATASET_PATH = Path("tests/benchmark_audited.csv")
K = 5


def load_questions(path):
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def retrieve(bot, question, method):
    if method == "vector":
        results = bot.retrieve_vector(question)
    elif method == "bm25":
        results = bot.retrieve_bm25(question)
    else:
        results = bot.retrieve(question)

    # Сохраняем порядок выдачи и убираем повторяющиеся страницы.
    pages = []

    for item in results:
        if not isinstance(item, tuple) or len(item) < 2:
            continue

        metadata = item[1]

        if not isinstance(metadata, dict):
            continue

        page = metadata.get("page")

        if page is not None:
            page = int(page)
            if page not in pages:
                pages.append(page)

    return pages[:K]


def parse_pages(value):
    if not value:
        return set()

    return {
        int(page.strip())
        for page in value.split(";")
        if page.strip()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["bm25", "vector", "hybrid"],
        default="bm25"
    )
    parser.add_argument(
        "--dataset",
        default=str(DATASET_PATH)
    )

    args = parser.parse_args()

    questions = load_questions(Path(args.dataset))
    bot = create_bot()

    precision_sum = 0.0
    recall_sum = 0.0
    reciprocal_sum = 0.0

    answerable_count = 0
    unanswerable_count = 0
    refusal_correct = 0

    for item in questions:
        question = item["question"]
        relevant = parse_pages(item.get("relevant_pages", ""))

        answerable = str(item.get("answerable", "1")).strip() in (
            "1", "true", "True"
        )

        found = retrieve(bot, question, args.method)

        if not answerable:
            unanswerable_count += 1

            if not found:
                refusal_correct += 1

            continue

        answerable_count += 1

        hits = set(found) & relevant

        precision_sum += len(hits) / K

        if relevant:
            recall_sum += len(hits) / len(relevant)

        reciprocal_rank = 0.0

        for rank, page in enumerate(found, start=1):
            if page in relevant:
                reciprocal_rank = 1.0 / rank
                break

        reciprocal_sum += reciprocal_rank

    print(f"Метод: {args.method}")
    print(f"Количество вопросов: {len(questions)}")

    if answerable_count:
        print(
            f"Precision@{K}: "
            f"{precision_sum / answerable_count:.4f} "
            f"(n={answerable_count})"
        )
        print(
            f"Recall@{K}: "
            f"{recall_sum / answerable_count:.4f} "
            f"(n={answerable_count})"
        )
        print(
            f"MRR@{K}: "
            f"{reciprocal_sum / answerable_count:.4f}"
        )
    else:
        print("Нет вопросов с ответами для расчёта метрик.")

    if unanswerable_count:
        print(
            "Корректный отказ retrieval: "
            f"{refusal_correct / unanswerable_count:.4f} "
            f"(n={unanswerable_count})"
        )
    else:
        print("В наборе нет вопросов без ответа.")


if __name__ == "__main__":
    main()
