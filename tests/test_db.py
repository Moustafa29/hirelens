"""Integration tests against a real PostgreSQL with pgvector.

Skipped unless TEST_DATABASE_URL is set. With docker compose running:
    TEST_DATABASE_URL=postgresql://hirelens:hirelens@localhost:5433/hirelens_test
The tests drop and recreate the candidates table, so never point this at real data.
"""

import os

import pytest

from app.schemas import CVProfile

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to run database tests")


@pytest.fixture
def store():
    from app.db import CandidateStore

    s = CandidateStore(URL, dim=3)
    with s.connect() as conn:
        conn.execute("DROP TABLE IF EXISTS candidates")
    s.init_schema()
    return s


def profile(name: str, skills: list[str]) -> CVProfile:
    return CVProfile(full_name=name, email=f"{name.lower()}@example.com", skills=skills)


def test_add_get_list_delete(store):
    cid = store.add("hash-a", profile("Ada", ["Python", "PostgreSQL"]), "Python PostgreSQL", [1, 0, 0])
    assert store.get(cid).skills == ["Python", "PostgreSQL"]
    assert store.find_by_hash("hash-a") == cid
    [row] = store.all()
    assert (row.full_name, row.skills) == ("Ada", 2)
    assert store.delete(cid) and store.get(cid) is None


def test_same_hash_is_stored_once(store):
    first = store.add("same", profile("Ada", []), "x", [1, 0, 0])
    second = store.add("same", profile("Ada", []), "x", [1, 0, 0])
    assert first == second and len(store.all()) == 1


def test_vector_search_orders_by_cosine(store):
    near = store.add("n", profile("Near", []), "a", [1, 0.1, 0])
    far = store.add("f", profile("Far", []), "b", [0, 0, 1])
    mid = store.add("m", profile("Mid", []), "c", [1, 1, 0])
    assert store.vector_search([1, 0, 0], 10) == [near, mid, far]


def test_text_search_matches_phrases_and_any_skill(store):
    llm = store.add("1", profile("Llm", []), "LLM APIs FastAPI Python", [1, 0, 0])
    sql = store.add("2", profile("Sql", []), "PostgreSQL SQL", [1, 0, 0])
    store.add("3", profile("None", []), "Excel Figma", [1, 0, 0])
    assert store.text_search('"LLM APIs"', 10) == [llm]
    assert set(store.text_search('"FastAPI" OR "PostgreSQL"', 10)) == {llm, sql}
    assert store.text_search('"fastapi"', 10) == [llm]  # case-insensitive


def test_arabic_text_is_searchable(store):
    cid = store.add("ar", profile("Arabic", []), "مهندس ذكاء اصطناعي Python", [1, 0, 0])
    assert store.text_search('"ذكاء اصطناعي"', 10) == [cid]
