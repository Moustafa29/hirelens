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


class QuotaExceededError(ProviderUnavailableError):
    """Every model failed because its usage quota is used up: retrying soon will not help."""


def _is_quota_error(err: Exception) -> bool:
    text = str(err).lower()
    return "quota" in text or "resource_exhausted" in text


def _model_chain(model: str | None, fallbacks: bool = True) -> list[str]:
    primary = model or os.getenv("LLM_MODEL", "gemini/gemini-4-hydrogen")
    if not fallbacks:
        return [primary]
    others = [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
    return [primary, *[m for m in others if m != primary]]


def _completion_with_fallback(models: list[str], **kwargs):
    """Call litellm.completion on each model in turn until one answers. Returns (response, model)."""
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
    errors, quota_only = [], True
    for name in models:
        start = time.perf_counter()
        try:
            response = litellm.completion(
                model=name,
                # Few retries and a bounded timeout: a hanging model should hand over to the
                # next one, not hold the request for minutes.
                num_retries=int(os.getenv("LLM_RETRIES", "1")),
                timeout=float(os.getenv("LLM_TIMEOUT", "90")),
                **kwargs,
            )
            latency = (time.perf_counter() - start) * 1000
            tin, tout = tokens(response)
            record(Call("chat", name, True, latency, tin, tout, price(name, response, tin, tout)))
            log.info("Model %s answered in %.0f ms (%d+%d tokens)", name, latency, tin, tout)
            return response, name
        except transient as err:
            record(Call("chat", name, False, (time.perf_counter() - start) * 1000))
            log.warning("Model %s failed with %s: %s", name, type(err).__name__, str(err)[:200])
            errors.append(f"{name}: {type(err).__name__}")
            quota_only = quota_only and _is_quota_error(err)
    error = QuotaExceededError if quota_only and errors else ProviderUnavailableError
    raise error("All models unavailable: " + "; ".join(errors))


def litellm_completer(model: str | None = None, fallbacks: bool = True) -> Completer:
    """fallbacks=False uses only `model`, e.g. to benchmark one model on its own."""
    models = _model_chain(model, fallbacks)

    def complete(messages: list[dict], schema: type[BaseModel]) -> str:
        response, name = _completion_with_fallback(models, messages=messages, response_format=schema)
        complete.last_model = name  # which model in the chain actually answered
        return response.choices[0].message.content

    complete.last_model = None
    return complete


# A tool chat takes messages and tool definitions and returns the assistant message as a dict,
# possibly with tool_calls. Used by the screening agent.
ToolChat = Callable[[list[dict], list[dict]], dict]


def litellm_tool_chat(model: str | None = None) -> ToolChat:
    models = _model_chain(model)

    def chat(messages: list[dict], tools: list[dict]) -> dict:
        response, _ = _completion_with_fallback(models, messages=messages, tools=tools)
        # Keep every field the provider returned (e.g. Gemini thought signatures on tool calls):
        # the next turn must send the assistant message back unchanged.
        message = response.choices[0].message.model_dump(exclude_none=True)
        message.setdefault("content", "")
        return message

    return chat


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
