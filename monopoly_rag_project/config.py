from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "chroma_db"
PDF_PATH = DATA_DIR / "00009.pdf"
BENCHMARK_PATH = BASE_DIR / "tests" / "benchmark.csv"

COLLECTION_NAME = "monopoly_rules_v1"
EMBEDDING_MODEL = "BAAI/bge-m3"
OLLAMA_MODEL = "qwen3:1.7b"
OLLAMA_URL = "http://localhost:11434/api/chat"

# Размер задан в символах, а не токенах. Подбирается экспериментально.
from segmentation import CHUNK_SIZE, CHUNK_OVERLAP
TOP_K = 10
# Для Chroma distance при hnsw:space=cosine: 0 — совпадение, 2 — противоположные векторы.
# Значение 0.55 — стартовый порог, НЕ экспериментально установленная граница.
MAX_DISTANCE = 0.55
REQUEST_TIMEOUT = 180
