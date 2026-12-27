"""API key protection.

Set API_KEY in .env to require an `X-API-Key` header on every endpoint that reads candidate data,
changes data or calls an LLM. /health and the web page stay open. With no API_KEY set, the API is
open (local development) and a warning is logged at startup.
"""

import logging
import os
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

log = logging.getLogger("hirelens.security")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Set API_KEY in .env to enable")


def configured_key() -> str | None:
    return os.getenv("API_KEY") or None


def warn_if_open() -> None:
    if not configured_key():
        log.warning("API_KEY is not set: every endpoint is open. Set it before deploying.")


async def require_api_key(key: str | None = Security(api_key_header)) -> None:
    expected = configured_key()
    if expected is None:
        return
    # Constant-time comparison, so response timing reveals nothing about the key
    if key is None or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid API key (X-API-Key header).")
