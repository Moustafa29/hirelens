import pytest

from app.main import app, get_embedder


@pytest.fixture(autouse=True)
def isolate_app(monkeypatch):
    """No real embedding calls in tests, no API key from a local .env, and no fake leaking between tests."""
    monkeypatch.delenv("API_KEY", raising=False)
    app.dependency_overrides[get_embedder] = lambda: None
    yield
    app.dependency_overrides.clear()
