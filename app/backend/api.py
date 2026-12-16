
"""
api.py — FastAPI backend
Serves the RAG pipeline over HTTP.
Run with: python run.py  (or directly: uvicorn app.backend.api:app --port 8000)
"""

import time, json, datetime
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.core.issue_logging import get_issue_logger
from app.core.rag_engine import get_engine
from openai import APIConnectionError, APIStatusError
from typing import Optional

LOG_FILE = Path(__file__).parent.parent / "query_log.jsonl"
issue_logger = get_issue_logger()

app = FastAPI(
    title       = "Let's Talk AI Assistant",
    description = "Support chatbot APIs for Let's Talk documentation.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def log_request_issues(request, call_next):
    try:
        response = await call_next(request)
    except Exception as e:
        issue_logger.error("API request failed: %s", type(e).__name__)
        raise
    if response.status_code >= 400:
        issue_logger.error("API request returned HTTP %s", response.status_code)
    return response

# ── Startup: initialise engine once ──────────────────────────────────────────
@app.on_event("startup")
def startup():
    try:
        get_engine()   # builds/loads index on first call
    except Exception as e:
        issue_logger.error("API startup failed: %s", type(e).__name__)
        raise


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
        issue_logger.error("LLM API connection failed: %s", type(e).__name__)
        raise HTTPException(
            status_code=503,
            detail="The configured LLM API is unavailable. Check LLM_API_BASE_URL and network connectivity.",
        ) from e
    except APIStatusError as e:
        issue_logger.error("LLM API returned HTTP %s", e.status_code)
        if e.status_code == 404:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"LLM model '{engine.model}' or API endpoint was not found. "
                    f"Check LLM_MODEL and LLM_API_BASE_URL. Provider message: {e.message}"
                ),
            ) from e
        raise HTTPException(
            status_code=502,
            detail=f"LLM API request failed: {e.message}",
        ) from e
    except Exception as e:
        issue_logger.error("API query failed: %s", type(e).__name__)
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
    return {"categories": ["product", "pricing", "features", "troubleshooting"]}
