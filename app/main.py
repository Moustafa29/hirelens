"""HireLens API."""

import asyncio
import logging
import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import TypeVar

import psycopg
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.db import CandidateStore, store_from_env
from app.embeddings import Embedder, litellm_embedder
from app.llm import (
    Completer,
    ExtractionError,
    ProviderUnavailableError,
    QuotaExceededError,
    ToolChat,
    litellm_completer,
    litellm_tool_chat,
)
from app.pdf import EmptyPDFError, extract_text
from app.schemas import (
    CandidateOut,
    CandidateSummary,
    CVProfile,
    JobRequirements,
    JobText,
    MatchRequest,
    MatchResult,
    RankRequest,
    RankResponse,
    ScreeningResponse,
    ScreenRequest,
)
from app.security import require_api_key, warn_if_open
from app.services.agent import AgentDeps, screen
from app.services.cv_parser import parse_cv
from app.services.job_parser import parse_job
from app.services.matcher import match
from app.services.ranker import cv_hash, cv_search_text, rank
from app.usage import STATS, RequestUsage, current_request

load_dotenv()  # reads LLM_MODEL and API keys from .env
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="HireLens", description="AI CV screening and job matching")
warn_if_open()
PROTECTED = [Depends(require_api_key)]

MAX_PDF_BYTES = 5 * 1024 * 1024
T = TypeVar("T")


def get_completer() -> Completer:
    return litellm_completer()


def get_tool_chat() -> ToolChat:
    return litellm_tool_chat()


@lru_cache
def get_embedder() -> Embedder:
    return litellm_embedder()  # one shared instance, so its embedding cache lives across requests


async def run_llm(fn: Callable[..., T], *args) -> T:
    """Run a blocking LLM step off the event loop and map its failures to HTTP errors."""
    try:
        return await asyncio.to_thread(fn, *args)
    except ExtractionError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    except QuotaExceededError as err:
        raise HTTPException(
            status_code=503,
            detail="The AI provider's usage quota is used up for every configured model. "
            "Try again after it resets, or add another model to LLM_FALLBACK_MODELS.",
            headers={"Retry-After": "3600"},
        ) from err
    except ProviderUnavailableError as err:
        raise HTTPException(
            status_code=503,
            detail="Every AI model is busy or rate-limited right now. Try again in a minute.",
            headers={"Retry-After": "60"},
        ) from err


@lru_cache
def _store() -> CandidateStore | None:
    return store_from_env()  # connects and creates the schema once


def get_store() -> CandidateStore:
    store = _store()
    if store is None:
        raise HTTPException(status_code=503, detail="Database not configured: set DATABASE_URL in .env.")
    return store


@app.exception_handler(psycopg.OperationalError)
async def database_down(request: Request, err: psycopg.OperationalError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={"detail": "Database unavailable. Is it running? Try: docker compose up -d"},
    )


@app.middleware("http")
async def track_usage(request: Request, call_next):
    """Give each request its own usage record; report time, LLM calls, tokens and cost in headers."""
    usage = RequestUsage()
    token = current_request.set(usage)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    finally:
        current_request.reset(token)
    response.headers["X-Process-Time-Ms"] = str(round((time.perf_counter() - start) * 1000))
    if usage.calls:
        s = usage.summary()
        response.headers["X-LLM-Calls"] = str(s["calls"])
        response.headers["X-LLM-Failed-Calls"] = str(s["failed"])
        response.headers["X-LLM-Tokens"] = str(s["tokens"])
        response.headers["X-LLM-Cost-USD"] = "unknown" if s["cost_usd"] is None else f"{s['cost_usd']:.6f}"
        logging.getLogger("hirelens.usage").info("%s %s: %s", request.method, request.url.path, s)
    return response


@app.get("/stats", dependencies=PROTECTED)
async def stats() -> dict:
    """LLM and embedding usage per model since the server started: calls, failures, latency, tokens, cost."""
    return STATS.snapshot()


STATIC = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """The web page. It holds no data; every call it makes goes through the API (and its key)."""
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


async def read_pdf(file: UploadFile) -> bytes:
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 5 MB.")
    return data


def pdf_text(data: bytes) -> str:
    try:
        return extract_text(data)
    except EmptyPDFError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


async def read_cv_text(file: UploadFile) -> str:
    return pdf_text(await read_pdf(file))


@app.post("/cv/parse", response_model=CVProfile, dependencies=PROTECTED)
async def parse_cv_endpoint(file: UploadFile, complete: Completer = Depends(get_completer)) -> CVProfile:
    return await run_llm(parse_cv, await read_cv_text(file), complete)


@app.post("/jobs/parse", response_model=JobRequirements, dependencies=PROTECTED)
async def parse_job_endpoint(body: JobText, complete: Completer = Depends(get_completer)) -> JobRequirements:
    return await run_llm(parse_job, body.text, complete)


@app.post("/match", response_model=MatchResult, dependencies=PROTECTED)
async def match_endpoint(
    body: MatchRequest,
    complete: Completer = Depends(get_completer),
    embed: Embedder = Depends(get_embedder),
) -> MatchResult:
    """Score a parsed CV against a parsed job. Paste the outputs of /cv/parse and /jobs/parse."""
    return await run_llm(match, body.cv, body.job, complete, embed)


@app.post("/match/upload", response_model=MatchResult, dependencies=PROTECTED)
async def match_upload_endpoint(
    file: UploadFile,
    job_text: str = Form(min_length=30),
    complete: Completer = Depends(get_completer),
    embed: Embedder = Depends(get_embedder),
) -> MatchResult:
    """One step: upload a CV PDF and paste a job post. Parses both, then scores the match."""
    cv_text = await read_cv_text(file)
    # One call at a time: parallel calls burst past free-tier rate limits.
    cv = await run_llm(parse_cv, cv_text, complete)
    job = await run_llm(parse_job, job_text, complete)
    return await run_llm(match, cv, job, complete, embed)


# ---------- Candidates ----------


@app.post("/candidates", response_model=CandidateOut, dependencies=PROTECTED)
async def add_candidate(
    file: UploadFile,
    complete: Completer = Depends(get_completer),
    embed: Embedder = Depends(get_embedder),
    store: CandidateStore = Depends(get_store),
) -> CandidateOut:
    """Parse a CV PDF, embed it and store it. Uploading the same PDF again costs no LLM calls."""
    data = await read_pdf(file)
    digest = cv_hash(data)
    existing = await asyncio.to_thread(store.find_by_hash, digest)
    if existing is not None:
        return CandidateOut(id=existing, created=False, profile=await asyncio.to_thread(store.get, existing))
    profile = await run_llm(parse_cv, pdf_text(data), complete)
    search_text = cv_search_text(profile)
    [vector] = await run_llm(embed, [search_text])
    candidate_id = await asyncio.to_thread(store.add, digest, profile, search_text, vector)
    return CandidateOut(id=candidate_id, created=True, profile=profile)


@app.get("/candidates", response_model=list[CandidateSummary], dependencies=PROTECTED)
async def list_candidates(store: CandidateStore = Depends(get_store)) -> list[CandidateSummary]:
    rows = await asyncio.to_thread(store.all)
    return [CandidateSummary(id=r.id, full_name=r.full_name, email=r.email, skills=r.skills) for r in rows]


@app.get("/candidates/{candidate_id}", response_model=CVProfile, dependencies=PROTECTED)
async def get_candidate(candidate_id: int, store: CandidateStore = Depends(get_store)) -> CVProfile:
    profile = await asyncio.to_thread(store.get, candidate_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Candidate not found.")
    return profile


@app.delete("/candidates/{candidate_id}", status_code=204, dependencies=PROTECTED)
async def delete_candidate(candidate_id: int, store: CandidateStore = Depends(get_store)) -> None:
    if not await asyncio.to_thread(store.delete, candidate_id):
        raise HTTPException(status_code=404, detail="Candidate not found.")


@app.post("/jobs/rank", response_model=RankResponse, dependencies=PROTECTED)
async def rank_candidates(
    body: RankRequest,
    complete: Completer = Depends(get_completer),
    embed: Embedder = Depends(get_embedder),
    store: CandidateStore = Depends(get_store),
) -> RankResponse:
    """Rank stored candidates for a job post: hybrid retrieval (pgvector + full-text, fused with RRF),
    then rerank the top candidates with the skill matcher."""
    job = await run_llm(parse_job, body.text, complete)
    judge = complete if body.use_judge else None
    ranked = await run_llm(rank, job, store, embed, judge, body.top_k, body.shortlist)
    return RankResponse(job=job, candidates=ranked)


# ---------- Agent ----------


@app.post("/agent/screen", response_model=ScreeningResponse, dependencies=PROTECTED)
async def screen_candidates(
    body: ScreenRequest,
    complete: Completer = Depends(get_completer),
    chat: ToolChat = Depends(get_tool_chat),
    embed: Embedder = Depends(get_embedder),
    store: CandidateStore = Depends(get_store),
) -> ScreeningResponse:
    """A LangGraph agent screens stored candidates: it decides which tools to call (search, open
    profiles, check evidence), then returns a shortlist with interview questions and its full trace."""
    job = await run_llm(parse_job, body.text, complete)
    deps = AgentDeps(store=store, embed=embed, complete=complete, chat=chat)
    return await run_llm(screen, job, deps, body.max_steps)
