"""Text embeddings through LiteLLM, with an in-process cache.

Set EMBEDDING_MODEL (default "gemini/gemini-embedding-001") and EMBEDDING_DIM (default 768).
It uses the same API key as the chat model.
"""

import logging
import math
import os
from collections.abc import Callable

from app.llm import ProviderUnavailableError

log = logging.getLogger("hirelens.embeddings")

# An embedder takes texts and returns one vector per text, in order. Injected so tests need no network.
Embedder = Callable[[list[str]], list[list[float]]]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def cached(embed: Embedder) -> Embedder:
    """Wrap an embedder so each distinct text is embedded once per process."""
    cache: dict[str, list[float]] = {}

    def embed_cached(texts: list[str]) -> list[list[float]]:
        new = list(dict.fromkeys(t for t in texts if t not in cache))
        if new:
            cache.update(zip(new, embed(new)))
        return [cache[t] for t in texts]

    return embed_cached


def embedding_dim() -> int:
    """Vector size. Must match the database column, so it is fixed per deployment."""
    return int(os.getenv("EMBEDDING_DIM", "768"))


def litellm_embedder(model: str | None = None) -> Embedder:
    import litellm

    litellm.suppress_debug_info = True
    name = model or os.getenv("EMBEDDING_MODEL", "gemini/gemini-embedding-001")

    def embed(texts: list[str]) -> list[list[float]]:
        try:
            response = litellm.embedding(
                model=name, input=texts, dimensions=embedding_dim(), num_retries=2, timeout=60
            )
        except Exception as err:  # any provider failure: matching falls back to exact names
            log.warning("Embedding model %s failed with %s: %s", name, type(err).__name__, str(err)[:200])
            raise ProviderUnavailableError(f"{name}: {type(err).__name__}") from err
        vectors = [item["embedding"] if isinstance(item, dict) else item.embedding for item in response.data]
        if vectors and len(vectors[0]) != embedding_dim():
            raise ProviderUnavailableError(f"{name} returned {len(vectors[0])} dims, expected {embedding_dim()}")
        return vectors

    return cached(embed)
