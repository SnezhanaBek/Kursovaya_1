import hashlib
import json
import re
import fitz
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import PDF_PATH, DB_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from segmentation import split_page_text


def extract_pages(path=PDF_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл {path}. Поместите законно полученную инструкцию "
            "в data/00009.pdf."
        )
    pages = []
    with fitz.open(path) as pdf:
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if text:
                pages.append({"page": page_no, "text": text})
    if not pages:
        raise ValueError("В PDF не извлечён текст. Возможно, требуется OCR.")
    return pages


def build_documents(pages):
    docs = []
    for page in pages:
        for idx, chunk in enumerate(split_page_text(page["text"])):
            if not chunk.strip():
                continue
            docs.append(Document(
                page_content=chunk,
                metadata={
                    "source": PDF_PATH.name,
                    "edition": "Hasbro Monopoly Standard; проверить по экземпляру",
                    "page": int(page["page"]),
                    "section": "",
                    "subsection": "",
                    "chunk_index": int(idx),
                },
            ))
    return docs

def corpus_version():
    digest = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    return digest


def main():
    pages = extract_pages()
    docs = build_documents(pages)
    if not docs:
        raise RuntimeError("После сегментации не создано ни одного чанка.")
    version = corpus_version()
    for i, doc in enumerate(docs):
        doc.metadata["corpus_sha256"] = version
        doc.metadata["chunk_id"] = f"p{doc.metadata['page']}_c{i}"
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"trust_remote_code": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    # Пересоздаём коллекцию для исключения смешения версий корпуса.
    try:
        Chroma(
            collection_name=COLLECTION_NAME,
            persist_directory=str(DB_DIR),
            embedding_function=embeddings,
        ).delete_collection()
    except Exception:
        pass
    (PDF_PATH.parent.parent / "corpus.json").write_text(
        json.dumps([
            {"text": d.page_content, "metadata": d.metadata}
            for d in docs
        ], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_DIR),
        collection_metadata={"hnsw:space": "cosine", "corpus_sha256": version},
    )
    print(f"Индекс создан: страниц с текстом={len(pages)}, чанков={len(docs)}")
    print(f"SHA-256 корпуса: {version}")


if __name__ == "__main__":
    main()
