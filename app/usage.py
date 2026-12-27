"""LLM usage tracking: tokens, cost and latency per call, per request and since startup.

Every model call (chat or embedding, successful or failed) is recorded. The HTTP middleware in
main.py gives each request its own RequestUsage and adds a summary to the response headers.
GET /stats returns the totals per model since the server started.

Cost comes from LiteLLM's price list. For models it does not know, set LLM_PRICES in .env as JSON:
  LLM_PRICES={"gemini/gemini-helium": [0.10, 0.40]}   # USD per 1M input tokens, per 1M output tokens
"""

import json
import logging
import os
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field

log = logging.getLogger("hirelens.usage")


@dataclass
class Call:
    kind: str  # "chat" or "embedding"
    model: str
    ok: bool
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None  # None when the price is unknown


@dataclass
class RequestUsage:
    calls: list[Call] = field(default_factory=list)

    def summary(self) -> dict:
        costs = [c.cost_usd for c in self.calls if c.ok]
        return {
            "calls": len(self.calls),
            "failed": sum(not c.ok for c in self.calls),
            "tokens": sum(c.input_tokens + c.output_tokens for c in self.calls),
            "llm_ms": round(sum(c.latency_ms for c in self.calls)),
            # Only a total when every successful call had a known price
            "cost_usd": round(sum(costs), 6) if costs and None not in costs else None,
        }


class Stats:
    """Totals per model since startup. Thread-safe, because LLM calls run in worker threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_model: dict[str, dict] = {}

    def add(self, call: Call) -> None:
        with self._lock:
            s = self._by_model.setdefault(
                call.model,
                {"kind": call.kind, "calls": 0, "failed": 0, "latency_ms": 0.0, "tokens": 0, "cost_usd": 0.0},
            )
            s["calls"] += 1
            s["failed"] += not call.ok
            s["latency_ms"] += call.latency_ms
            s["tokens"] += call.input_tokens + call.output_tokens
            s["cost_usd"] += call.cost_usd or 0.0

    def snapshot(self) -> dict:
        with self._lock:
            return {
                model: {
                    "kind": s["kind"],
                    "calls": s["calls"],
                    "failed": s["failed"],
                    "avg_latency_ms": round(s["latency_ms"] / s["calls"]),
                    "tokens": s["tokens"],
                    "cost_usd": round(s["cost_usd"], 6),
                }
                for model, s in self._by_model.items()
            }

    def reset(self) -> None:
        with self._lock:
            self._by_model.clear()


STATS = Stats()
current_request: ContextVar[RequestUsage | None] = ContextVar("current_request", default=None)


def record(call: Call) -> None:
    STATS.add(call)
    usage = current_request.get()
    if usage is not None:
        usage.calls.append(call)


def price(model: str, response, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost of one response: LiteLLM's price list first, then LLM_PRICES from .env."""
    try:
        import litellm

        cost = litellm.completion_cost(completion_response=response)
        if cost:
            return float(cost)
    except Exception:  # unknown model, or a response without usage
        pass
    try:
        prices = json.loads(os.getenv("LLM_PRICES", "{}"))
    except json.JSONDecodeError:
        log.warning("LLM_PRICES is not valid JSON; ignoring it")
        return None
    if model in prices:
        per_m_in, per_m_out = prices[model]
        return (input_tokens * per_m_in + output_tokens * per_m_out) / 1_000_000
    return None


def tokens(response) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    get = usage.get if isinstance(usage, dict) else lambda k, d=0: getattr(usage, k, d)
    return int(get("prompt_tokens", 0) or 0), int(get("completion_tokens", 0) or 0)
