"""HireLens API."""

import asyncio

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile

from app.llm import Completer, ExtractionError, ProviderUnavailableError, litellm_completer
from app.pdf import EmptyPDFError, extract_text
from app.schemas import CVProfile
from app.services.cv_parser import parse_cv

load_dotenv()  # reads LLM_MODEL and API keys from .env

app = FastAPI(title="HireLens", description="AI CV screening and job matching")

MAX_PDF_BYTES = 5 * 1024 * 1024


def get_completer() -> Completer:
    return litellm_completer()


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
        # The LLM call is blocking, so run it off the event loop.
        return await asyncio.to_thread(parse_cv, text, complete)
    except EmptyPDFError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err
    except ExtractionError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err
    except ProviderUnavailableError as err:
        raise HTTPException(
            status_code=503,
            detail="The AI model is busy right now. Please try again in a minute.",
            headers={"Retry-After": "60"},
        ) from err
