"""HireLens API."""

import asyncio
import logging
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Form, HTTPException, UploadFile

from app.embeddings import Embedder, litellm_embedder
from app.llm import Completer, ExtractionError, ProviderUnavailableError, litellm_completer
from app.pdf import EmptyPDFError, extract_text
from app.schemas import CVProfile, JobRequirements, JobText, MatchRequest, MatchResult
from app.services.cv_parser import parse_cv
from app.services.job_parser import parse_job
from app.services.matcher import match

load_dotenv()  # reads LLM_MODEL and API keys from .env
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="HireLens", description="AI CV screening and job matching")

MAX_PDF_BYTES = 5 * 1024 * 1024
T = TypeVar("T")


def get_completer() -> Completer:
    return litellm_completer()


@lru_cache
def get_embedder() -> Embedder:
    return litellm_embedder()  # one shared instance, so its embedding cache lives across requests


async def run_llm(fn: Callable[..., T], *args) -> T:
    """Run a blocking LLM step off the event loop and map its failures to HTTP errors."""
    try:
        return await asyncio.to_thread(fn, *args)
    except ExtractionError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    except ProviderUnavailableError as err:
        raise HTTPException(
            status_code=503,
            detail="The AI model is busy right now. Please try again in a minute.",
            headers={"Retry-After": "60"},
        ) from err


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


async def read_cv_text(file: UploadFile) -> str:
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 5 MB.")
    try:
        return extract_text(data)
    except EmptyPDFError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err


@app.post("/cv/parse", response_model=CVProfile)
async def parse_cv_endpoint(file: UploadFile, complete: Completer = Depends(get_completer)) -> CVProfile:
    return await run_llm(parse_cv, await read_cv_text(file), complete)


@app.post("/jobs/parse", response_model=JobRequirements)
async def parse_job_endpoint(body: JobText, complete: Completer = Depends(get_completer)) -> JobRequirements:
    return await run_llm(parse_job, body.text, complete)


@app.post("/match", response_model=MatchResult)
async def match_endpoint(
    body: MatchRequest,
    complete: Completer = Depends(get_completer),
    embed: Embedder = Depends(get_embedder),
) -> MatchResult:
    """Score a parsed CV against a parsed job. Paste the outputs of /cv/parse and /jobs/parse."""
    return await run_llm(match, body.cv, body.job, complete, embed)


@app.post("/match/upload", response_model=MatchResult)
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
