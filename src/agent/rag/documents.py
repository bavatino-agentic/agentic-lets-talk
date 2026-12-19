"""Dataset loading, cleaning, chunking, and integrity helpers."""

import glob
import hashlib
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.agent.settings import CHUNK_OVERLAP, CHUNK_SIZE, DATASET_DIR


def dataset_checksum() -> str:
    files = sorted(glob.glob(str(DATASET_DIR / "**" / "*.txt"), recursive=True))
    digest = hashlib.md5()
    for filepath in files:
        digest.update(filepath.encode())
        digest.update(Path(filepath).read_bytes())
    return digest.hexdigest()


def load_chunks() -> list[dict]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for filepath in glob.glob(str(DATASET_DIR / "**" / "*.txt"), recursive=True):
        path = Path(filepath)
        raw = re.sub(r"\s+", " ", path.read_text(encoding="utf-8")).strip()
        if not raw:
            continue
        for index, chunk in enumerate(splitter.split_text(raw)):
            chunks.append(
                {
                    "text": chunk,
                    "doc_id": path.stem,
                    "category": path.parent.name,
                    "chunk_idx": index,
                    "filepath": filepath,
                }
            )
    return chunks


def format_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[{chunk['meta']['doc_id']}]\n{chunk['text']}" for chunk in chunks
    )
