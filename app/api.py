
"""
api.py — FastAPI backend
Serves the RAG pipeline over HTTP.
Run with: python launch.py  (or directly: uvicorn app.api:app --port 8000)
"""

import time, json, datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.rag_engine import get_engine
from openai import APIConnectionError, APIStatusError
from typing import Optional

LOG_FILE = Path(__file__).parent.parent / "query_log.jsonl"

app = FastAPI(
    title       = "TaskFlow FAQ Chatbot API",
    description = "RAG-powered support chatbot for TaskFlow documentation.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup: initialise engine once ──────────────────────────────────────────
@app.on_event("startup")
def startup():
    get_engine()   # builds/loads index on first call


# ── Schemas ───────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):

    question: str = Field(..., min_length=1, max_length=500, description="User question")
    category: Optional[str] = None

class QueryResponse(BaseModel):
    answer:     str
    sources:    list
    ok:         bool
    confidence: float
    latency_ms: int


# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse, summary="Ask a question")
def query(req: QueryRequest):
    engine = get_engine()
    t0     = time.time()

    try:
        result = engine.query(req.question, category=req.category)
    except APIConnectionError as e:
        raise HTTPException(
            status_code=503,
            detail="Ollama is unavailable. Start Ollama and ensure the configured model is installed.",
        ) from e
    except APIStatusError as e:
        if e.status_code == 404:
            raise HTTPException(
                status_code=503,
                detail=f"Ollama model '{engine.model}' is not installed. Run: ollama pull {engine.model}",
            ) from e
        raise HTTPException(
            status_code=502,
            detail=f"Ollama request failed: {e.message}",
        ) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    ms = int((time.time() - t0) * 1000)

    # Log every request
    log = {
        "ts":         datetime.datetime.utcnow().isoformat() + "Z",
        "question":   req.question,
        "category":   req.category,
        "answer":     result["answer"][:300],
        "sources":    result["sources"],
        "ok":         result["ok"],
        "confidence": result["confidence"],
        "latency_ms": ms,
        "model":      engine.model,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log) + "\n")

    return QueryResponse(**result, latency_ms=ms)


@app.get("/health", summary="Health check")
def health():
    engine = get_engine()
    return {
        "status":        "ok",
        "model":         engine.model,
        "chunks_indexed":len(engine.chunks),
        "prompt_version":"v1",
    }


@app.get("/categories", summary="List available filter categories")
def categories():
    return {"categories": ["pricing", "features", "troubleshooting"]}
