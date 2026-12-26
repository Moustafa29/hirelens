"""Provider-agnostic structured extraction.

Any LLM provider supported by LiteLLM works (OpenAI, Gemini, Claude, ...): set LLM_MODEL,
e.g. "gemini/gemini-2.5-flash" or "openai/gpt-4o-mini", plus that provider's API key.
"""

import os
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# A completer takes chat messages and a target schema and returns the model's raw text.
# Injecting it keeps the parsing logic testable without real API calls.
Completer = Callable[[list[dict], type[BaseModel]], str]


class ExtractionError(Exception):
    """Raised when the model keeps returning output that does not match the schema."""


def litellm_completer(model: str | None = None) -> Completer:
    import litellm  # imported lazily so tests don't need network or keys

    model = model or os.getenv("LLM_MODEL", "gemini/gemini-2.5-flash")

    def complete(messages: list[dict], schema: type[BaseModel]) -> str:
        response = litellm.completion(
            model=model,
            messages=messages,
            response_format=schema,
            temperature=0,
        )
        return response.choices[0].message.content

    return complete


def extract_structured(
    text: str,
    schema: type[T],
    system_prompt: str,
    complete: Completer,
    max_retries: int = 2,
) -> T:
    """Ask the model for JSON matching `schema`; if validation fails, show it the error and retry."""
    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    last_error: Exception | None = None
    for _ in range(max_retries + 1):
        raw = complete(messages, schema)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as err:
            last_error = err
            messages += [
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"That JSON failed validation:\n{err}\nReturn only corrected JSON.",
                },
            ]
    raise ExtractionError(f"No valid output after {max_retries + 1} attempts: {last_error}")
