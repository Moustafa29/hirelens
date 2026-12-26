"""HireLens API."""

import asyncio
from collections.abc import Callable
from typing import TypeVar

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile

from app.llm import Completer, ExtractionError, ProviderUnavailableError, litellm_completer
from app.pdf import EmptyPDFError, extract_text
from app.schemas import CVProfile, JobRequirements, JobText
from app.services.cv_parser import parse_cv
from app.services.job_parser import parse_job

load_dotenv()  # reads LLM_MODEL and API keys from .env

app = FastAPI(title="HireLens", description="AI CV screening and job matching")

MAX_PDF_BYTES = 5 * 1024 * 1024
T = TypeVar("T")


def get_completer() -> Completer:
    return litellm_completer()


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


@app.post("/cv/parse", response_model=CVProfile)
async def parse_cv_endpoint(file: UploadFile, complete: Completer = Depends(get_completer)) -> CVProfile:
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Upload a PDF file.")
    data = await file.read()
    if len(data) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 5 MB.")
    try:
        text = extract_text(data)
    except EmptyPDFError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    return await run_llm(parse_cv, text, complete)


@app.post("/jobs/parse", response_model=JobRequirements)
async def parse_job_endpoint(body: JobText, complete: Completer = Depends(get_completer)) -> JobRequirements:
    return await run_llm(parse_job, body.text, complete)
