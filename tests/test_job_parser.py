import json

from fastapi.testclient import TestClient

from app.main import app, get_completer
from app.services.job_parser import parse_job

JOB = {
    "title": "Junior AI Engineer",
    "location": "Cairo, Egypt",
    "work_model": "on-site",
    "seniority": "junior",
    "min_years_experience": 0,
    "required_skills": ["python", "FastAPI", "rag", "Git"],
    "nice_to_have_skills": ["LangGraph", "docker", "Python"],
    "responsibilities": ["Build RAG pipelines", "Evaluate LLM outputs"],
}


def constant(output):
    return lambda messages, schema: output


def test_parse_job_normalises_skills_and_removes_overlap():
    job = parse_job("job post text", constant(json.dumps(JOB)))
    assert job.required_skills == ["Python", "FastAPI", "RAG", "Git"]
    # "Python" is already required, so it is not repeated as nice-to-have.
    assert job.nice_to_have_skills == ["LangGraph", "Docker"]
    assert job.seniority == "junior"


def test_jobs_endpoint():
    app.dependency_overrides[get_completer] = lambda: constant(json.dumps(JOB))
    response = TestClient(app).post("/jobs/parse", json={"text": "We are hiring a Junior AI Engineer in Cairo..."})
    assert response.status_code == 200
    assert response.json()["work_model"] == "on-site"


def test_jobs_endpoint_rejects_short_text():
    app.dependency_overrides[get_completer] = lambda: constant(json.dumps(JOB))
    response = TestClient(app).post("/jobs/parse", json={"text": "too short"})
    assert response.status_code == 422
