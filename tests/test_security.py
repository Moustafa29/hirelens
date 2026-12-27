from fastapi.testclient import TestClient

from app.main import app, get_store
from tests.test_ranker import PROFILES, FakeStore


class ListingStore(FakeStore):
    def all(self):
        return []


def client(monkeypatch, key: str | None) -> TestClient:
    if key:
        monkeypatch.setenv("API_KEY", key)
    app.dependency_overrides[get_store] = lambda: ListingStore(PROFILES, [], [])
    return TestClient(app)


def test_open_when_no_key_is_configured(monkeypatch):
    assert client(monkeypatch, None).get("/candidates").status_code == 200


def test_key_required_when_configured(monkeypatch):
    c = client(monkeypatch, "s3cret")
    assert c.get("/candidates").status_code == 401
    assert c.get("/candidates", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/candidates", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_health_stays_open(monkeypatch):
    assert client(monkeypatch, "s3cret").get("/health").status_code == 200


def test_every_data_or_llm_route_is_protected(monkeypatch):
    c = client(monkeypatch, "s3cret")
    for method, path in [
        ("post", "/cv/parse"),
        ("post", "/jobs/parse"),
        ("post", "/match"),
        ("post", "/match/upload"),
        ("post", "/candidates"),
        ("get", "/candidates/1"),
        ("delete", "/candidates/1"),
        ("post", "/jobs/rank"),
        ("post", "/agent/screen"),
        ("get", "/stats"),
    ]:
        assert getattr(c, method)(path).status_code == 401, path


def test_web_page_is_served_and_open(monkeypatch):
    response = client(monkeypatch, "s3cret").get("/")
    assert response.status_code == 200
    assert "HireLens" in response.text and "esc(" in response.text
