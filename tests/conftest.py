import pytest

from app.main import app


@pytest.fixture(autouse=True)
def clear_overrides():
    """Make sure one test's fake LLM never leaks into another test."""
    yield
    app.dependency_overrides.clear()
