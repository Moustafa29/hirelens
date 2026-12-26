"""CV-to-job matching.

Each job skill is matched in two steps:
1. Exact name (after normalisation), against CV skills and project technologies.
2. By meaning, with embeddings, against CV skills, technologies and highlights. A close match earns
   full credit, a related one half credit, and the CV text that earned it is returned as evidence.

The score is computed in code so it is consistent, explainable and testable.
The LLM only writes the explanation, and it is given the computed facts so it cannot invent new ones.
If embeddings are unavailable, matching falls back to exact names instead of failing.
"""

import json
import logging
import os

from app.embeddings import Embedder, cosine
from app.llm import Completer, ProviderUnavailableError, extract_structured
from app.schemas import CVProfile, JobRequirements, MatchExplanation, MatchResult, SkillEvidence

log = logging.getLogger("hirelens.matcher")

WEIGHT_REQUIRED = 0.70
WEIGHT_NICE = 0.15
WEIGHT_EXPERIENCE = 0.15

EXPLAIN_PROMPT = """You explain how well a candidate fits a job, for a busy recruiter.
You get the candidate profile, the job requirements, and facts already computed by the system:
exact matches, partial matches (related experience, not the exact tool, with the CV evidence),
missing skills, experience fit and the score. Rules:
- Base every statement on the given data. Never invent skills, roles or numbers.
- Do not change or recompute the score.
- Describe a partial match as related experience, never as having the exact skill.
- strengths: up to 3, each pointing to concrete evidence (a role, project or result).
- gaps: up to 3, the most important missing or weak requirements.
- summary: two plain sentences.
Return JSON that matches the provided schema."""


def thresholds() -> tuple[float, float]:
    """Similarity needed for full and for half credit. Tunable per embedding model."""
    return float(os.getenv("SEMANTIC_STRONG", "0.80")), float(os.getenv("SEMANTIC_PARTIAL", "0.70"))


def candidate_skills(cv: CVProfile) -> set[str]:
    """Skills listed on the CV plus technologies used in projects, compared case-insensitively."""
    skills = {s.lower() for s in cv.skills}
    for project in cv.projects:
        skills |= {t.lower() for t in project.technologies}
    return skills


def evidence_texts(cv: CVProfile) -> list[str]:
    """Everything a job skill can be matched against by meaning."""
    texts = list(cv.skills)
    for project in cv.projects:
        texts += project.technologies + project.highlights
    for role in cv.experience:
        texts += role.highlights
    return list(dict.fromkeys(t for t in texts if t))


def experience_fit(cv: CVProfile, job: JobRequirements) -> float:
    if not job.min_years_experience:
        return 1.0
    years = cv.years_of_experience or 0.0
    return round(min(1.0, years / job.min_years_experience), 2)


def semantic_credit(skills: list[str], evidence: list[str], embed: Embedder) -> dict[str, SkillEvidence]:
    """Best CV evidence for each skill, kept only when it clears the partial threshold."""
    if not skills or not evidence:
        return {}
    vectors = embed(skills + evidence)
    skill_vecs, evidence_vecs = vectors[: len(skills)], vectors[len(skills) :]
    strong, partial = thresholds()
    credited = {}
    for skill, vec in zip(skills, skill_vecs):
        sims = [cosine(vec, e) for e in evidence_vecs]
        best = max(range(len(sims)), key=sims.__getitem__)
        log.info("Best evidence for %r: %.3f %r", skill, sims[best], evidence[best][:80])
        if sims[best] >= partial:
            credited[skill] = SkillEvidence(
                skill=skill,
                evidence=evidence[best],
                similarity=round(sims[best], 3),
                credit=1.0 if sims[best] >= strong else 0.5,
            )
    return credited


def assess(skills: list[str], cv: CVProfile, embed: Embedder | None) -> tuple[dict, bool]:
    """Return matched, partial and missing skills, their evidence and coverage, plus whether embeddings ran."""
    have = candidate_skills(cv)
    exact = [s for s in skills if s.lower() in have]
    rest = [s for s in skills if s.lower() not in have]

    credited, used_embeddings = {}, False
    if embed and rest:
        try:
            credited = semantic_credit(rest, evidence_texts(cv), embed)
            used_embeddings = True
        except ProviderUnavailableError:
            log.warning("Embeddings unavailable; matching on exact names only")

    matched = exact + [s for s in rest if s in credited and credited[s].credit == 1.0]
    partial = [s for s in rest if s in credited and credited[s].credit < 1.0]
    missing = [s for s in rest if s not in credited]
    points = len(exact) + sum(e.credit for e in credited.values())
    coverage = points / len(skills) if skills else 1.0
    return {
        "matched": matched,
        "partial": partial,
        "missing": missing,
        "evidence": list(credited.values()),
        "coverage": coverage,
    }, used_embeddings or not rest


def score_match(cv: CVProfile, job: JobRequirements, embed: Embedder | None = None) -> dict:
    required, req_semantic = assess(job.required_skills, cv, embed)
    nice, nice_semantic = assess(job.nice_to_have_skills, cv, embed)
    exp_fit = experience_fit(cv, job)
    score = 100 * (
        WEIGHT_REQUIRED * required["coverage"] + WEIGHT_NICE * nice["coverage"] + WEIGHT_EXPERIENCE * exp_fit
    )
    return {
        "score": round(score),
        "required_matched": required["matched"],
        "required_partial": required["partial"],
        "required_missing": required["missing"],
        "nice_to_have_matched": nice["matched"],
        "nice_to_have_partial": nice["partial"],
        "semantic_evidence": required["evidence"] + nice["evidence"],
        "semantic_matching": bool(embed) and req_semantic and nice_semantic,
        "experience_fit": exp_fit,
    }


def match(cv: CVProfile, job: JobRequirements, complete: Completer, embed: Embedder | None = None) -> MatchResult:
    facts = score_match(cv, job, embed)
    facts_for_llm = {**facts, "semantic_evidence": [e.model_dump() for e in facts["semantic_evidence"]]}
    payload = json.dumps(
        {"candidate": cv.model_dump(), "job": job.model_dump(), "computed_facts": facts_for_llm},
        ensure_ascii=False,
    )
    explanation = extract_structured(payload, MatchExplanation, EXPLAIN_PROMPT, complete)
    return MatchResult(
        **facts,
        summary=explanation.summary,
        strengths=explanation.strengths[:3],
        gaps=explanation.gaps[:3],
    )
