import json

from fastapi.testclient import TestClient

from app.main import app, get_completer
from app.schemas import CVProfile, JobRequirements
from app.services.matcher import experience_fit, match, score_match

CV = CVProfile(
    full_name="Test Candidate",
    skills=["Python", "Docker", "Git"],
    years_of_experience=0.7,
    projects=[{"name": "RAG", "technologies": ["FAISS", "PostgreSQL"]}],
)
JOB = JobRequirements(
    title="AI Engineer",
    min_years_experience=1,
    required_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
    nice_to_have_skills=["pgvector", "FAISS"],
)
EXPLANATION = {"summary": "Good fit.", "strengths": ["a", "b", "c", "d"], "gaps": ["FastAPI"]}


def test_project_technologies_count_as_skills():
    facts = score_match(CV, JOB)
    assert facts["required_matched"] == ["Python", "PostgreSQL", "Docker"]
    assert facts["required_missing"] == ["FastAPI"]
    assert facts["nice_to_have_matched"] == ["FAISS"]


def test_score_formula():
    # 0.70 * 3/4 + 0.15 * 1/2 + 0.15 * 0.7 = 0.705 -> 70 (Python rounds half to even)
    assert score_match(CV, JOB)["score"] == round(100 * (0.70 * 0.75 + 0.15 * 0.5 + 0.15 * 0.7))


def test_experience_fit():
    assert experience_fit(CV, JOB) == 0.7
    assert experience_fit(CV, JOB.model_copy(update={"min_years_experience": None})) == 1.0
    assert experience_fit(CV.model_copy(update={"years_of_experience": 5}), JOB) == 1.0


def test_no_required_skills_counts_as_full_coverage():
    job = JobRequirements(title="Generalist")
    assert score_match(CV, job)["score"] == 100


def test_match_uses_llm_only_for_text_and_caps_lists():
    result = match(CV, JOB, lambda messages, schema: json.dumps(EXPLANATION))
    assert result.score == score_match(CV, JOB)["score"]
    assert result.summary == "Good fit."
    assert len(result.strengths) == 3


def test_match_endpoint():
    app.dependency_overrides[get_completer] = lambda: (lambda m, s: json.dumps(EXPLANATION))
    response = TestClient(app).post("/match", json={"cv": CV.model_dump(), "job": JOB.model_dump()})
    assert response.status_code == 200
    assert response.json()["required_missing"] == ["FastAPI"]


def test_match_upload_parses_both_then_scores():
    from app.schemas import MatchExplanation
    from tests.test_api import make_pdf

    def fake(messages, schema):
        if schema is CVProfile:
            return CV.model_dump_json()
        if schema is JobRequirements:
            return JOB.model_dump_json()
        assert schema is MatchExplanation
        return json.dumps(EXPLANATION)

    app.dependency_overrides[get_completer] = lambda: fake
    response = TestClient(app).post(
        "/match/upload",
        files={"file": ("cv.pdf", make_pdf("Test Candidate, AI Engineer"), "application/pdf")},
        data={"job_text": "AI Engineer. Requirements: Python, FastAPI, PostgreSQL, Docker."},
    )
    assert response.status_code == 200
    assert response.json()["score"] == score_match(CV, JOB)["score"]
