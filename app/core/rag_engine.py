"""
rag_engine.py — Core RAG pipeline
Reusable core pipeline shared by application entry points.
Builds the index once, persists it to disk, loads instantly on subsequent runs.
"""

import os, glob, re, json, pickle, hashlib
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer, CrossEncoder
import chromadb
from chromadb.config import Settings
import re

load_dotenv()

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parents[2]
DATA_DIR    = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
PROMPTS_DIR = DATA_DIR / "prompts"
INDEX_DIR   = DATA_DIR / "index_store"
INDEX_DIR.mkdir(exist_ok=True)

CHROMA_PATH  = str(INDEX_DIR / "chroma_db")
CHUNKS_PATH  = INDEX_DIR / "chunks.pkl"
CHECKSUM_PATH= INDEX_DIR / "dataset_checksum.txt"
COLLECTION_NAME = "lets-talk"

# ── Constants — change these to tune behaviour ────────────────────────────────
CHUNK_SIZE     = 300
CHUNK_OVERLAP  = 50
EMBED_MODEL    = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVE = 8
TOP_K          = 4
PROMPT_VERSION = "v1"
TEMPERATURE    = 0.0
# Reasoning models count hidden thinking toward this output budget.
MAX_TOKENS       = 4000
RETRY_MAX_TOKENS = 6000


# ── LLM client (set via .env) ─────────────────────────────────────────────────
def get_llm_client():
    base_url = os.environ.get("LLM_API_BASE_URL")
    api_key = os.environ.get("LLM_API_KEY")

    if not base_url:
        raise EnvironmentError(
            "No LLM API base URL found. Set LLM_API_BASE_URL in your .env file."
        )

    return OpenAI(
        base_url=base_url,
        api_key=api_key or "not-required",
    )

def get_model_name():
    model = os.environ.get("LLM_MODEL")
    if not model:
        raise EnvironmentError(
            "No LLM model configured. Set LLM_MODEL in your .env file."
        )
    return model


# ── Dataset checksum — detect if files changed ────────────────────────────────
def _dataset_checksum() -> str:
    files = sorted(glob.glob(str(DATASET_DIR / "**" / "*.txt"), recursive=True))
    h = hashlib.md5()
    for fp in files:
        h.update(fp.encode())
        h.update(Path(fp).read_bytes())
    return h.hexdigest()


# ── Load and chunk documents ──────────────────────────────────────────────────
def _load_chunks() -> list:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for fp in glob.glob(str(DATASET_DIR / "**" / "*.txt"), recursive=True):
        raw = re.sub(r"\s+", " ", Path(fp).read_text(encoding="utf-8")).strip()
        if not raw:
            continue
        for i, chunk in enumerate(splitter.split_text(raw)):
            chunks.append({
                "text":      chunk,
                "doc_id":    Path(fp).stem,
                "category":  Path(fp).parent.name,
                "chunk_idx": i,
                "filepath":  fp,
            })
    return chunks


# ── Build or load persistent index ───────────────────────────────────────────
class RAGEngine:
    def __init__(self):
        print("Initialising RAG engine...")
        self.encoder  = SentenceTransformer(EMBED_MODEL)
        self.reranker = CrossEncoder(RERANKER_MODEL)
        self.client   = get_llm_client()
        self.model    = get_model_name()
        self._load_prompts()
        self._build_or_load_index()
        print(f"RAG engine ready — {len(self.chunks)} chunks, model: {self.model}")

    def _load_prompts(self):
        pdir = PROMPTS_DIR / PROMPT_VERSION
        self.system_prompt = (pdir / "system.txt").read_text(encoding="utf-8")
        self.user_template = (pdir / "user_template.txt").read_text(encoding="utf-8")

    def _build_or_load_index(self):
        current_checksum = f"{_dataset_checksum()}:{COLLECTION_NAME}"
        saved_checksum   = CHECKSUM_PATH.read_text().strip() if CHECKSUM_PATH.exists() else ""

        if current_checksum == saved_checksum and CHUNKS_PATH.exists():
            # ── Load from disk ────────────────────────────────────────────────
            print("Loading existing index from disk...")
            self.chunks = pickle.loads(CHUNKS_PATH.read_bytes())
            self.db = chromadb.PersistentClient(path=CHROMA_PATH)
            self.collection = self.db.get_collection(COLLECTION_NAME)
            print(f"Index loaded — {len(self.chunks)} chunks.")
        else:
            # ── Build fresh index ─────────────────────────────────────────────
            print("Building index (first run or dataset changed)...")
            self.chunks = _load_chunks()

            # Clear old chroma data if exists
            import shutil
            if Path(CHROMA_PATH).exists():
                shutil.rmtree(CHROMA_PATH)

            self.db = chromadb.PersistentClient(path=CHROMA_PATH)
            self.collection = self.db.get_or_create_collection(COLLECTION_NAME)

            texts = [c["text"] for c in self.chunks]
            ids   = [f"{c['doc_id']}_{c['chunk_idx']}" for c in self.chunks]
            metas = [{k: v for k, v in c.items() if k != "text"} for c in self.chunks]

            print(f"Embedding {len(texts)} chunks...")
            embeddings = self.encoder.encode(texts, show_progress_bar=True).tolist()
            self.collection.add(documents=texts, embeddings=embeddings, ids=ids, metadatas=metas)

            # Save to disk
            CHUNKS_PATH.write_bytes(pickle.dumps(self.chunks))
            CHECKSUM_PATH.write_text(current_checksum)
            print("Index built and saved to disk.")

    # ── Retrieve ──────────────────────────────────────────────────────────────
    def retrieve(self, query: str, category: str = None) -> list:
        q_emb  = self.encoder.encode([query]).tolist()
        where  = {"category": category} if category else None
        result = self.collection.query(
            query_embeddings=q_emb,
            n_results=TOP_K_RETRIEVE,
            where=where,
        )
        candidates = [
            {"text": t, "meta": m}
            for t, m in zip(result["documents"][0], result["metadatas"][0])
        ]
        scores = self.reranker.predict([(query, c["text"]) for c in candidates])
        ranked = sorted(zip(scores, candidates), reverse=True)
        return [c for _, c in ranked[:TOP_K]]

    # ── Format context ────────────────────────────────────────────────────────
    def format_context(self, chunks: list) -> str:
        return "\n\n---\n\n".join(
            f"[{c['meta']['doc_id']}]\n{c['text']}" for c in chunks
        )

    # ── Validate output ───────────────────────────────────────────────────────
    def validate(self, answer: str, sources: list) -> bool:
        if not answer:
            return False
    
        if "source:" not in answer.lower():
            return False
    
        cited = answer.lower().split("source:")[-1].strip().strip(".,\n\r ")

        
        # Check if any retrieved source appears anywhere in the answer
        for source in sources:
            if source.lower() in cited:
                return True
                
        return False


    # ── Main query method ─────────────────────────────────────────────────────
    def query(self, question: str, category: str = None) -> dict:
        retrieved = self.retrieve(question, category=category)
        if not retrieved:
            return {
                "answer":     "I don't have information on that in the documentation.",
                "sources":    [],
                "ok":         False,
                "confidence": 0.0,
            }

        context = self.format_context(retrieved)
        sources = [c["meta"]["doc_id"] for c in retrieved]

        system = self.system_prompt.format(product_name="Let's Talk")
        user   = self.user_template.format(context=context, question=question)

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )

        answer = (response.choices[0].message.content or "").strip()
        complete = self.validate(answer, sources)
        if response.choices[0].finish_reason == "length" or not complete:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "The previous response was incomplete. Provide the entire "
                            "answer now. Cover every requested point from the context, "
                            "finish every sentence, and end with the required Source line."
                        ),
                    },
                ],
                max_tokens=RETRY_MAX_TOKENS,
                temperature=TEMPERATURE,
            )

        answer = (response.choices[0].message.content or "").strip()
        ok     = self.validate(answer, sources)
        
        # set confidence - you may refine the logic if needed
        confidence = 0.0

        if ok and len(retrieved) >= 2:
            confidence = 0.85
        
        elif ok:
            confidence = 0.70
        
        elif len(retrieved) > 0:
            confidence = 0.55 # retrieved something but validation failed

        return {
            "answer":     answer,
            "sources":    sources,
            "ok":         ok,
            "confidence": confidence,
        }


# ── Singleton — one instance shared across the app ───────────────────────────
_engine: RAGEngine = None

def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine
