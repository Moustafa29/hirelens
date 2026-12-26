import pytest

from app.main import app, get_embedder


@pytest.fixture(autouse=True)
def isolate_app():
    """No real embedding calls in tests, and no fake leaking from one test into another."""
    app.dependency_overrides[get_embedder] = lambda: None
    yield
    app.dependency_overrides.clear()
