import json

import pytest

from app.llm import ExtractionError
from app.services.cv_parser import parse_cv

VALID = {
    "full_name": "Moustafa Ahmed",
    "email": "test@example.com",
    "skills": ["Python", "PyTorch"],
    "years_of_experience": 0.7,
    "experience": [{"title": "Junior AI Engineer", "company": "Globant", "start": "2026-01", "end": "2026-08"}],
    "education": [{"degree": "B.Sc. Computing and Data Science", "institution": "Alexandria University"}],
}


def fake(outputs):
    """A completer that returns the given outputs in order and records the calls."""
    calls = []

    def complete(messages, schema):
        calls.append(list(messages))
        return outputs[len(calls) - 1]

    complete.calls = calls
    return complete


def test_parses_valid_json():
    profile = parse_cv("cv text", fake([json.dumps(VALID)]))
    assert profile.full_name == "Moustafa Ahmed"
    assert profile.experience[0].company == "Globant"
    assert profile.location is None


def test_retries_with_validation_error_then_succeeds():
    complete = fake(['{"email": "missing name"}', json.dumps(VALID)])
    profile = parse_cv("cv text", complete)
    assert profile.full_name == "Moustafa Ahmed"
    assert len(complete.calls) == 2
    assert "failed validation" in complete.calls[1][-1]["content"]


def test_skills_and_project_technologies_are_normalised():
    data = dict(
        VALID,
        skills=["pytorch", "Docker", "docker"],
        projects=[{"name": "Bilingual RAG", "technologies": ["faiss", "hugging face"]}],
    )
    profile = parse_cv("cv text", fake([json.dumps(data)]))
    assert profile.skills == ["PyTorch", "Docker"]
    assert profile.projects[0].technologies == ["FAISS", "Hugging Face Transformers"]


def test_gives_up_after_max_retries():
    with pytest.raises(ExtractionError):
        parse_cv("cv text", fake(["not json"] * 3))


LONG_CV = "Moustafa Ahmed. Skills: Python, PyTorch, Docker. " * 40


def test_incomplete_parse_of_long_cv_is_sent_back():
    sparse = {**VALID, "skills": [], "experience": [{"title": "Junior AI Engineer", "company": "Globant"}]}
    full = {**VALID, "experience": [{**VALID["experience"][0], "highlights": ["Fine-tuned YOLOv8"]}]}
    complete = fake([json.dumps(sparse), json.dumps(full)])
    profile = parse_cv(LONG_CV, complete)
    assert profile.skills == ["Python", "PyTorch"]
    assert "no skills and no experience highlights" in complete.calls[1][-1]["content"]


def test_short_text_with_no_skills_is_accepted():
    sparse = {**VALID, "skills": []}
    assert parse_cv("Moustafa Ahmed, recent graduate.", fake([json.dumps(sparse)])).skills == []


def test_short_cv_with_a_skills_section_must_return_skills():
    # Like the benchmark's sample CVs: about 500 characters, with Skills and Experience sections
    text = ("Omar Hassan. Skills: Python, FastAPI, PostgreSQL. Experience: Backend Engineer at Nile Payments. " * 4)[
        :500
    ]
    empty = {**VALID, "skills": [], "experience": []}
    full = {**VALID, "experience": [{**VALID["experience"][0], "highlights": ["Built APIs"]}]}
    complete = fake([json.dumps(empty), json.dumps(full)])
    assert parse_cv(text, complete).skills
    assert "no skills and no experience" in complete.calls[1][-1]["content"]
