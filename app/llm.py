"""Provider-agnostic structured extraction.

Any LLM provider supported by LiteLLM works (OpenAI, Gemini, Claude, ...): set LLM_MODEL,
e.g. "gemini/gemini-4-hydrogen" or "openai/gpt-4o-mini", plus that provider's API key.
Optional LLM_FALLBACK_MODELS (comma-separated) are tried in order when a model is busy or down.
"""

import logging
import os
import time
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.usage import Call, price, record, tokens

T = TypeVar("T", bound=BaseModel)
log = logging.getLogger("hirelens.llm")

# A completer takes chat messages and a target schema and returns the model's raw text.
# Injecting it keeps the parsing logic testable without real API calls.
Completer = Callable[[list[dict], type[BaseModel]], str]


class ExtractionError(Exception):
    """Raised when the model keeps returning output that does not match the schema."""


class ProviderUnavailableError(Exception):
    """Raised when every configured model is overloaded, rate-limited or unreachable."""


def _model_chain(model: str | None) -> list[str]:
    primary = model or os.getenv("LLM_MODEL", "gemini/gemini-4-hydrogen")
    fallbacks = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
    return [primary, *fallbacks]


def litellm_completer(model: str | None = None) -> Completer:
    import litellm  # imported lazily so tests don't need network or keys

    litellm.suppress_debug_info = True  # no "Provider List" banner on every failed call

    # Temporary provider problems worth retrying or falling back on.
    transient = (
        litellm.exceptions.ServiceUnavailableError,
        litellm.exceptions.RateLimitError,
        litellm.exceptions.Timeout,
        litellm.exceptions.APIConnectionError,
        litellm.exceptions.InternalServerError,
    )
    models = _model_chain(model)

    def complete(messages: list[dict], schema: type[BaseModel]) -> str:
        errors = []
        for name in models:
            start = time.perf_counter()
            try:
                response = litellm.completion(
                    model=name,
                    messages=messages,
                    response_format=schema,
                    # Few retries and a short timeout: a hanging model should hand over to the
                    # next one quickly, not hold the request for minutes.
                    num_retries=int(os.getenv("LLM_RETRIES", "1")),
                    timeout=float(os.getenv("LLM_TIMEOUT", "90")),
                )
                latency = (time.perf_counter() - start) * 1000
                tin, tout = tokens(response)
                record(Call("chat", name, True, latency, tin, tout, price(name, response, tin, tout)))
                log.info("Model %s answered in %.0f ms (%d+%d tokens)", name, latency, tin, tout)
                complete.last_model = name  # which model in the chain actually answered
                return response.choices[0].message.content
            except transient as err:
                record(Call("chat", name, False, (time.perf_counter() - start) * 1000))
                log.warning("Model %s failed with %s: %s", name, type(err).__name__, str(err)[:200])
                errors.append(f"{name}: {type(err).__name__}")
        raise ProviderUnavailableError("All models unavailable: " + "; ".join(errors))

    complete.last_model = None
    return complete


def extract_structured(
    text: str,
    schema: type[T],
    system_prompt: str,
    complete: Completer,
    max_retries: int = 2,
    check: Callable[[T], str | None] | None = None,
) -> T:
    """Ask the model for JSON matching `schema`; if validation fails, show it the error and retry.

    `check` catches output that is valid JSON but clearly incomplete. It returns a problem
    description (sent back to the model) or None if the output is acceptable.
    """
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    last_error: Exception | None = None
    for _ in range(max_retries + 1):
        raw = complete(messages, schema)
        try:
            result = schema.model_validate_json(raw)
        except ValidationError as err:
            last_error, problem = err, f"That JSON failed validation:\n{err}"
        else:
            problem = check(result) if check else None
            if problem is None:
                return result
            last_error = ValueError(problem)
            log.warning("Output failed quality check: %s", problem)
        messages += [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": f"{problem}\nReturn only corrected JSON."},
        ]
    raise ExtractionError(f"No valid output after {max_retries + 1} attempts: {last_error}")
