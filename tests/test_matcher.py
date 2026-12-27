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
    app.dependency_overrides[get_completer] = lambda: lambda m, s: json.dumps(EXPLANATION)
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


# ---------- Semantic matching ----------


def fake_embedder(known: dict[str, list[float]]):
    """Known texts get fixed vectors; any other text gets its own unrelated direction."""
    extra: dict[str, int] = {}
    calls = []

    def embed(texts):
        calls.append(list(texts))
        out = []
        for t in texts:
            if t in known:
                out.append(known[t] + [0.0] * 50)
            else:
                vec = [0.0] * 53
                vec[3 + extra.setdefault(t, len(extra)) % 50] = 1.0
                out.append(vec)
        return out

    embed.calls = calls
    return embed


SEMANTIC_VECTORS = {
    "pgvector": [1.0, 0.0, 0.0],
    "FAISS": [0.95, 0.05, 0.0],  # cosine ~1.0 -> strong
    "FastAPI": [0.0, 1.0, 0.0],
    "Docker": [0.0, 0.72, 0.69],  # cosine ~0.72 -> partial
}


def test_semantic_match_gives_full_and_partial_credit_with_evidence():
    facts = score_match(CV, JOB, fake_embedder(SEMANTIC_VECTORS))
    assert facts["matching_method"] == "embeddings"
    # FastAPI is not on the CV, but Docker is related enough for half credit
    assert facts["required_partial"] == ["FastAPI"]
    assert facts["required_missing"] == []
    # pgvector earns full credit from FAISS
    assert facts["nice_to_have_matched"] == ["FAISS", "pgvector"]
    evidence = {e.skill: e for e in facts["semantic_evidence"]}
    assert evidence["pgvector"].evidence == "FAISS" and evidence["pgvector"].credit == 1.0
    assert evidence["FastAPI"].evidence == "Docker" and evidence["FastAPI"].credit == 0.5
    # required 3.5/4, nice 2/2, experience 0.7
    assert facts["score"] == round(100 * (0.70 * 3.5 / 4 + 0.15 * 1 + 0.15 * 0.7))


def test_unrelated_skills_stay_missing():
    facts = score_match(CV, JOB, fake_embedder({}))
    assert facts["required_missing"] == ["FastAPI"]
    assert facts["semantic_evidence"] == []


def test_only_unmatched_skills_are_embedded():
    embed = fake_embedder(SEMANTIC_VECTORS)
    score_match(CV, JOB, embed)
    embedded_skills = {t for call in embed.calls for t in call} - set(CV.skills) - {"FAISS", "PostgreSQL"}
    assert embedded_skills == {"FastAPI", "pgvector"}


def test_embedding_outage_falls_back_to_exact_names():
    from app.llm import ProviderUnavailableError

    def down(texts):
        raise ProviderUnavailableError("embeddings down")

    facts = score_match(CV, JOB, down)
    assert facts["matching_method"] == "exact"
    assert facts["score"] == score_match(CV, JOB)["score"]


def test_embedding_cache_embeds_each_text_once():
    from app.embeddings import cached

    seen = []
    embed = cached(lambda texts: (seen.extend(texts), [[1.0] for _ in texts])[1])
    embed(["a", "b"])
    embed(["b", "c", "c"])
    assert seen == ["a", "b", "c"]


# ---------- LLM judge ----------


def judging_completer(labels: dict[str, str]):
    """Fake LLM: judges each skill with the given label, citing its top candidate; explains matches."""
    from app.schemas import SkillJudgements

    def complete(messages, schema):
        if schema is SkillJudgements:
            items = json.loads(messages[1]["content"])
            return json.dumps(
                {
                    "judgements": [
                        {
                            "id": it["id"],
                            "label": labels.get(it["skill"], "none"),
                            "evidence": None if labels.get(it["skill"], "none") == "none" else it["candidates"][0],
                            "reason": "test",
                        }
                        for it in items
                    ]
                }
            )
        return json.dumps(EXPLANATION)

    return complete


def test_judge_decides_credit_not_similarity():
    # Docker is similar to FastAPI (0.72), but the judge says it is not the same skill
    facts = score_match(CV, JOB, fake_embedder(SEMANTIC_VECTORS), judging_completer({"pgvector": "partial"}))
    assert facts["matching_method"] == "embeddings+llm_judge"
    assert facts["required_missing"] == ["FastAPI"]
    assert facts["nice_to_have_partial"] == ["pgvector"]
    [evidence] = facts["semantic_evidence"]
    assert (evidence.skill, evidence.evidence, evidence.credit) == ("pgvector", "FAISS", 0.5)


def test_one_judge_call_covers_required_and_nice_to_have():
    calls = []
    base = judging_completer({})

    def counting(messages, schema):
        calls.append(schema.__name__)
        return base(messages, schema)

    match(CV, JOB, counting, fake_embedder(SEMANTIC_VECTORS))
    assert calls == ["SkillJudgements", "MatchExplanation"]


def test_judge_must_cite_given_evidence():
    from app.schemas import JudgeItem
    from app.services.skill_judge import judge

    invented = json.dumps({"judgements": [{"id": 0, "label": "strong", "evidence": "10 years of FastAPI"}]})
    honest = json.dumps({"judgements": [{"id": 0, "label": "partial", "evidence": "Flask"}]})
    replies = iter([invented, honest])
    verdicts = judge([JudgeItem(id=0, skill="FastAPI", candidates=["Flask", "Docker"])], lambda m, s: next(replies))
    assert verdicts[0].label == "partial"


def test_judge_outage_falls_back_to_thresholds():
    from app.llm import ProviderUnavailableError

    def down(messages, schema):
        raise ProviderUnavailableError("busy")

    facts = score_match(CV, JOB, fake_embedder(SEMANTIC_VECTORS), down)
    assert facts["matching_method"] == "embeddings"
    assert facts["required_partial"] == ["FastAPI"]


# ---------- Core skills ----------


def test_missing_core_skill_costs_double():
    plain = score_match(CV, JOB)
    core = score_match(CV, JOB.model_copy(update={"core_skills": ["FastAPI"]}))
    # required coverage: 3/4 normally, (1+1+1+0*2)/5 when FastAPI is core
    assert core["score"] == round(100 * (0.70 * 3 / 5 + 0.15 * 0.5 + 0.15 * 0.7))
    assert core["score"] < plain["score"]
    assert core["core_missing"] == ["FastAPI"]


def test_matched_core_skill_raises_score():
    core = score_match(CV, JOB.model_copy(update={"core_skills": ["Python"]}))
    assert core["score"] == round(100 * (0.70 * 4 / 5 + 0.15 * 0.5 + 0.15 * 0.7))
    assert core["core_missing"] == []
