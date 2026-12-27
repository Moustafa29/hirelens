import json

from fastapi.testclient import TestClient

from app.main import app, get_completer, get_embedder, get_store
from app.schemas import CVProfile, JobRequirements
from app.services.ranker import cv_search_text, keyword_query, rank, rrf
from tests.test_api import make_pdf
from tests.test_cv_parser import VALID
from tests.test_matcher import fake_embedder


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in fused] == [1, 3, 2, 4]
    assert fused[0][1] == 1 / 61 + 1 / 62


def test_keyword_query_quotes_phrases_and_strips_quotes():
    job = JobRequirements(title="x", required_skills=["LLM APIs", 'Py"thon'], nice_to_have_skills=["LLM APIs"])
    assert keyword_query(job) == '"LLM APIs" OR "Py thon"'


def test_cv_search_text_covers_roles_skills_and_projects():
    cv = CVProfile(
        full_name="Test",
        skills=["Python"],
        experience=[{"title": "AI Engineer", "company": "Globant", "highlights": ["Cut latency 70%"]}],
        projects=[{"name": "RAG", "technologies": ["FAISS"], "highlights": ["33k chunks"]}],
    )
    text = cv_search_text(cv)
    for part in ["AI Engineer at Globant", "Python", "RAG", "FAISS", "33k chunks", "Cut latency 70%"]:
        assert part in text


class FakeStore:
    """In-memory stand-in for CandidateStore with fixed retrieval results."""

    def __init__(self, profiles: dict[int, CVProfile], semantic: list[int], keyword: list[int]):
        self.profiles, self.semantic, self.keyword = profiles, semantic, keyword
        self.hashes: dict[str, int] = {}
        self.added = []

    def vector_search(self, query, limit):
        return self.semantic[:limit]

    def text_search(self, query, limit):
        return self.keyword[:limit]

    def get(self, candidate_id):
        return self.profiles.get(candidate_id)

    def find_by_hash(self, digest):
        return self.hashes.get(digest)

    def add(self, digest, profile, search_text, embedding):
        new_id = max(self.profiles, default=0) + 1
        self.profiles[new_id], self.hashes[digest] = profile, new_id
        self.added.append((profile.full_name, search_text, embedding))
        return new_id


JOB = JobRequirements(title="Backend Engineer", required_skills=["Python", "FastAPI", "PostgreSQL"])
PROFILES = {
    1: CVProfile(full_name="Strong", skills=["Python", "FastAPI", "PostgreSQL"]),
    2: CVProfile(full_name="Partial", skills=["Python"]),
    3: CVProfile(full_name="Weak", skills=["Excel"]),
}


def test_rank_reranks_retrieved_candidates_by_match_score():
    store = FakeStore(PROFILES, semantic=[2, 1, 3], keyword=[2, 1])
    ranked = rank(JOB, store, fake_embedder({}), None, top_k=3)  # unrelated vectors: exact names decide
    assert [c.full_name for c in ranked] == ["Strong", "Partial", "Weak"]
    assert ranked[0].retrieval_rank == 2  # retrieval put it second; reranking fixed that
    assert ranked[0].found_by == ["semantic", "keyword"]
    assert ranked[2].found_by == ["semantic"]


def test_rank_only_reranks_top_k():
    store = FakeStore(PROFILES, semantic=[3, 2, 1], keyword=[])
    assert [c.id for c in rank(JOB, store, lambda t: [[1.0] for _ in t], None, top_k=1)] == [3]


def client_with_store(store, llm_output: str = json.dumps(VALID)) -> TestClient:
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_completer] = lambda: lambda m, s: llm_output
    app.dependency_overrides[get_embedder] = lambda: lambda texts: [[0.5, 0.5] for _ in texts]
    return TestClient(app)


def test_same_pdf_twice_is_parsed_once():
    store = FakeStore({}, [], [])
    client = client_with_store(store)
    pdf = make_pdf("Moustafa Ahmed - Junior AI Engineer at Globant")
    first = client.post("/candidates", files={"file": ("cv.pdf", pdf, "application/pdf")}).json()
    second = client.post("/candidates", files={"file": ("cv.pdf", pdf, "application/pdf")}).json()
    assert first["created"] is True and second["created"] is False
    assert first["id"] == second["id"]
    assert len(store.added) == 1


def test_rank_endpoint():
    job_json = JOB.model_dump_json()
    client = client_with_store(FakeStore(PROFILES, semantic=[1, 2], keyword=[1]), job_json)
    response = client.post(
        "/jobs/rank", json={"text": "Backend Engineer. Python, FastAPI and PostgreSQL.", "use_judge": False}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["job"]["title"] == "Backend Engineer"
    assert body["candidates"][0]["full_name"] == "Strong"


def test_missing_database_gives_clear_503():
    app.dependency_overrides.pop(get_store, None)
    import app.main as main

    main._store.cache_clear()
    import os

    old = os.environ.pop("DATABASE_URL", None)
    try:
        response = TestClient(app).get("/candidates")
    finally:
        main._store.cache_clear()
        if old is not None:
            os.environ["DATABASE_URL"] = old
    assert response.status_code == 503
    assert "DATABASE_URL" in response.json()["detail"]


def test_rank_judges_all_candidates_in_one_call():
    from tests.test_matcher import SEMANTIC_VECTORS, judging_completer

    calls = []
    base = judging_completer({"FastAPI": "partial"})

    def counting(messages, schema):
        calls.append(schema.__name__)
        return base(messages, schema)

    store = FakeStore(PROFILES, semantic=[1, 2, 3], keyword=[])
    ranked = rank(JOB, store, fake_embedder(SEMANTIC_VECTORS), counting, top_k=3)
    assert calls == ["SkillJudgements"]  # one call for three candidates
    assert all(c.matching_method == "embeddings+llm_judge" for c in ranked if c.full_name != "Strong")


def test_large_judge_batches_are_split(monkeypatch):
    import app.services.matcher as matcher

    monkeypatch.setattr(matcher, "JUDGE_BATCH", 2)
    from tests.test_matcher import judging_completer

    calls = []
    base = judging_completer({})

    def counting(messages, schema):
        calls.append(len(json.loads(messages[1]["content"])))
        return base(messages, schema)

    retrieved = {f"skill{i}": [("evidence", 0.5)] for i in range(5)}
    out = matcher.judge_many([retrieved], counting)
    assert calls == [2, 2, 1]
    assert out == [{}]
