"""Shared RAG configuration and paths."""

from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
PROMPTS_DIR = DATA_DIR / "prompts"
INDEX_DIR = DATA_DIR / "index_store"
CHROMA_PATH = str(INDEX_DIR / "chroma_db")
CHUNKS_PATH = INDEX_DIR / "chunks.pkl"
CHECKSUM_PATH = INDEX_DIR / "dataset_checksum.txt"
COLLECTION_NAME = "lets-talk"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVE = 8
TOP_K = 4
PROMPT_VERSION = "v1"
TEMPERATURE = 0.0
MAX_TOKENS = 4000
RETRY_MAX_TOKENS = 6000

INDEX_DIR.mkdir(exist_ok=True)
