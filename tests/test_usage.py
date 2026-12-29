import json
import types

from fastapi.testclient import TestClient

from app.main import app, get_completer
from app.usage import STATS, Call, RequestUsage, Stats, price, record
from tests.test_cv_parser import VALID


def test_stats_aggregate_per_model():
    stats = Stats()
    stats.add(Call("chat", "m1", True, 100, 10, 5, 0.001))
    stats.add(Call("chat", "m1", False, 300))
    stats.add(Call("embedding", "e1", True, 20, 8, 0, None))
    snap = stats.snapshot()
    assert snap["m1"] == {
        "kind": "chat",
        "calls": 2,
        "failed": 1,
        "avg_latency_ms": 200,
        "tokens": 15,
        "cost_usd": 0.001,
    }
    assert snap["e1"]["tokens"] == 8


def test_request_cost_is_unknown_if_any_price_is_unknown():
    usage = RequestUsage([Call("chat", "a", True, 1, 1, 1, 0.5), Call("chat", "b", True, 1, 1, 1, None)])
    assert usage.summary()["cost_usd"] is None
    usage = RequestUsage([Call("chat", "a", True, 1, 1, 1, 0.5), Call("chat", "b", False, 1)])
    assert usage.summary()["cost_usd"] == 0.5  # failed calls are not billed


def test_price_falls_back_to_env_prices(monkeypatch):
    monkeypatch.setenv("LLM_PRICES", json.dumps({"my/model": [1.0, 2.0]}))
    assert price("my/model", None, 1_000_000, 500_000) == 2.0
    assert price("other/model", None, 10, 10) is None


def test_usage_headers_on_responses():
    def complete(messages, schema):
        record(Call("chat", "fake/model", True, 42, 100, 20, 0.0003))
        return json.dumps(VALID)

    app.dependency_overrides[get_completer] = lambda: complete
    from tests.test_api import make_pdf

    response = TestClient(app).post("/cv/parse", files={"file": ("cv.pdf", make_pdf("CV text"), "application/pdf")})
    assert response.status_code == 200
    assert response.headers["x-llm-calls"] == "1"
    assert response.headers["x-llm-tokens"] == "120"
    assert response.headers["x-llm-cost-usd"] == "0.000300"
    assert "x-process-time-ms" in response.headers
    assert TestClient(app).get("/stats").json()["fake/model"]["calls"] >= 1


def test_requests_without_llm_calls_have_no_llm_headers():
    response = TestClient(app).get("/health")
    assert "x-llm-calls" not in response.headers
    assert "x-process-time-ms" in response.headers


def test_litellm_completer_records_success_and_failure(monkeypatch):
    import litellm

    from app.llm import litellm_completer

    def fake_completion(model, **kwargs):
        if model == "bad/model":
            raise litellm.exceptions.ServiceUnavailableError("busy", llm_provider="x", model=model)
        message = types.SimpleNamespace(content='{"ok": true}')
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=message)],
            usage={"prompt_tokens": 7, "completion_tokens": 3},
        )

    monkeypatch.setattr(litellm, "completion", fake_completion)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "good/model")
    STATS.reset()
    complete = litellm_completer("bad/model")
    assert complete([], object) == '{"ok": true}'
    assert complete.last_model == "good/model"
    snap = STATS.snapshot()
    assert snap["bad/model"]["failed"] == 1
    assert snap["good/model"]["tokens"] == 10


def test_quota_errors_are_reported_as_quota_not_busy(monkeypatch):
    import litellm
    import pytest

    from app.llm import QuotaExceededError, litellm_completer

    def no_quota(model, **kwargs):
        raise litellm.exceptions.RateLimitError("You exceeded your current quota", llm_provider="x", model=model)

    monkeypatch.setattr(litellm, "completion", no_quota)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "b/model")
    with pytest.raises(QuotaExceededError):
        litellm_completer("a/model")([], object)

    app.dependency_overrides[get_completer] = lambda: litellm_completer("a/model")
    response = TestClient(app).post("/jobs/parse", json={"text": "A job post that is long enough to parse."})
    assert response.status_code == 503
    assert "quota" in response.json()["detail"]


def test_mixed_failures_are_reported_as_busy(monkeypatch):
    import litellm
    import pytest

    from app.llm import ProviderUnavailableError, QuotaExceededError, litellm_completer

    def fail(model, **kwargs):
        if model == "a/model":
            raise litellm.exceptions.RateLimitError("You exceeded your current quota", llm_provider="x", model=model)
        raise litellm.exceptions.ServiceUnavailableError("high demand", llm_provider="x", model=model)

    monkeypatch.setattr(litellm, "completion", fail)
    monkeypatch.setenv("LLM_FALLBACK_MODELS", "b/model")
    with pytest.raises(ProviderUnavailableError) as info:
        litellm_completer("a/model")([], object)
    assert not isinstance(info.value, QuotaExceededError)
