"""FastAPI app with cited GST goods-rate answers (milestone 5).

Endpoints:
  GET  /health  {"status": "ok", "entries": <count from DB>}
  POST /search  {"query": "...", "k": 5, "mode": "hybrid"}
                -> ranked results (description, hsn, rates,
                   notification, schedule, serial_no, score)
  POST /ask     {"query": "..."} -> short answer built ONLY from the
                top retrieved rows, with citations, or a plain
                statement of uncertainty when retrieval is weak.
  GET  /        minimal single-page UI (api/static/index.html)

Answers are extractive by default: no paid API key is needed or used.
ANSWER_PROVIDER is the plug point for a future LLM provider; when it
is unset (or "extractive") the built-in cited answer is produced and
no key is required. Answers are never tax advice: every /ask
response carries the goods-rates-only scope note.

Run: uv run uvicorn api.main:app --port 8000
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from retrieval.search import (
    DatabaseConnectionError,
    _connect,
    _get_model,
    _get_reranker,
)
from retrieval.search import search as hybrid_search

logger = logging.getLogger("gst_rag.api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UI_PATH = Path(__file__).resolve().parent / "static" / "index.html"
SCOPE_NOTE = (
    "Goods GST rates only, based on the rate table; this is not tax advice."
)
# Hybrid final scores are cross-encoder-scale logits interpolated with
# the fusion score; below this the top match is too weak to state as
# an answer, so /ask reports uncertainty with candidates instead.
CONFIDENCE_THRESHOLD = -5.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load embedding + reranker models once at startup, not per request.
    logger.info("Loading embedding and reranker models...")
    start = time.perf_counter()
    _get_model()
    if os.environ.get("ANSWER_PROVIDER", "extractive") != "vector-only":
        _get_reranker()
    logger.info("Models loaded in %.1fs", time.perf_counter() - start)
    yield


app = FastAPI(title="GST RAG", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str
    k: int = 5
    mode: str = "hybrid"


class AskRequest(BaseModel):
    query: str


def get_entry_count() -> int:
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM gst_entries")
            return int(cur.fetchone()[0])


def _clean_query(query: str) -> str:
    cleaned = (query or "").strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Query must not be empty.")
    return cleaned


def _public_row(row: dict) -> dict:
    score = row.get("final_score")
    if score is None:
        score = row.get("rerank_score")
    if score is None:
        score = row.get("similarity")
    return {
        "description": row.get("description"),
        "hsn": row.get("hsn"),
        "gst_rate": row.get("gst_rate"),
        "cgst": row.get("cgst"),
        "sgst": row.get("sgst"),
        "igst": row.get("igst"),
        "notification": row.get("notification"),
        "schedule": row.get("schedule"),
        "serial_no": row.get("serial_no"),
        "score": float(score) if score is not None else None,
    }


def _fmt(value: object) -> str:
    return "-" if value is None else f"{float(value):g}"


def _citation(row: dict) -> str:
    hsn = row.get("hsn") or "no HSN listed"
    return (
        f"HSN {hsn}, GST {_fmt(row.get('gst_rate'))}% "
        f"(CGST {_fmt(row.get('cgst'))}% + SGST {_fmt(row.get('sgst'))}% within a state; "
        f"IGST {_fmt(row.get('igst'))}% inter-state), "
        f"Notification {row.get('notification')}, "
        f"Schedule {row.get('schedule')}, S. No. {row.get('serial_no')}"
    )


def _is_confident(results: list[dict]) -> bool:
    if not results:
        return False
    top = results[0]
    if top.get("exact_hsn_match"):
        return True
    score = top.get("final_score")
    if score is None:
        score = top.get("similarity")
    return score is not None and float(score) >= CONFIDENCE_THRESHOLD


def build_answer(query: str, results: list[dict]) -> dict:
    """Build a cited answer only from retrieved rows (no LLM)."""
    provider = os.environ.get("ANSWER_PROVIDER", "extractive")
    # Future LLM providers plug in behind ANSWER_PROVIDER; anything
    # other than a configured provider falls back to extractive, and
    # no provider is required for this milestone.
    _ = provider
    public = [_public_row(r) for r in results]
    if not results:
        return {
            "query": query,
            "answer": "I could not find any matching GST entry for that question.",
            "confident": False,
            "citations": [],
            "results": [],
            "scope_note": SCOPE_NOTE,
        }
    if _is_confident(results):
        top = results[0]
        answer = (
            f"The closest matching entry is: {top.get('description')} "
            f"[{_citation(top)}]."
        )
        citations = [_citation(top)]
        cited = public[:1]
    else:
        candidates = "; ".join(
            f"{r.get('description')} [{_citation(r)}]" for r in results[:3]
        )
        answer = (
            "I can't confidently identify a single GST entry for that "
            f"question from the retrieved results. Closest candidates: {candidates}."
        )
        citations = [_citation(r) for r in results[:5]]
        cited = public[:5]
    return {
        "query": query,
        "answer": answer,
        "confident": _is_confident(results),
        "citations": citations,
        "results": cited,
        "scope_note": SCOPE_NOTE,
    }


def _log(query: str, mode: str, start: float, results: list[dict]) -> None:
    top_hsn = results[0].get("hsn") if results else None
    logger.info(
        "query=%r mode=%s latency_ms=%.1f top_hsn=%s",
        query, mode, (time.perf_counter() - start) * 1000, top_hsn,
    )


@app.get("/health")
def health():
    start = time.perf_counter()
    try:
        entries = get_entry_count()
    except Exception as exc:
        logger.warning("health DB check failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Database is unavailable.") from exc
    _log("/health", "-", start, [])
    return {"status": "ok", "entries": entries}


@app.post("/search")
def search_endpoint(request: SearchRequest):
    query = _clean_query(request.query)
    if request.mode not in ("vector", "hybrid"):
        raise HTTPException(status_code=422, detail="mode must be 'vector' or 'hybrid'.")
    if not 1 <= request.k <= 20:
        raise HTTPException(status_code=422, detail="k must be between 1 and 20.")
    start = time.perf_counter()
    try:
        results = hybrid_search(query, k=request.k, mode=request.mode)
    except DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _log(query, request.mode, start, results)
    return {"query": query, "mode": request.mode, "results": [_public_row(r) for r in results]}


@app.post("/ask")
def ask_endpoint(request: AskRequest):
    query = _clean_query(request.query)
    start = time.perf_counter()
    try:
        results = hybrid_search(query, k=5, mode="hybrid")
    except DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    _log(query, "hybrid", start, results)
    return build_answer(query, results)


@app.get("/")
def ui():
    return FileResponse(UI_PATH)
