"""CV-to-job matching.

The score is computed in code so it is consistent, explainable and testable.
The LLM only writes the explanation, and it is given the computed facts so it cannot invent new ones.
"""

import json

from app.llm import Completer, extract_structured
from app.schemas import CVProfile, JobRequirements, MatchExplanation, MatchResult

WEIGHT_REQUIRED = 0.70
WEIGHT_NICE = 0.15
WEIGHT_EXPERIENCE = 0.15

EXPLAIN_PROMPT = """You explain how well a candidate fits a job, for a busy recruiter.
You get the candidate profile, the job requirements, and facts already computed by the system
(matched and missing skills, experience fit, score). Rules:
- Base every statement on the given data. Never invent skills, roles or numbers.
- Do not change or recompute the score.
- strengths: up to 3, each pointing to concrete evidence (a role, project or result).
- gaps: up to 3, the most important missing or weak requirements.
- summary: two plain sentences.
Return JSON that matches the provided schema."""


def candidate_skills(cv: CVProfile) -> set[str]:
    """Skills listed on the CV plus technologies used in projects, compared case-insensitively."""
    skills = {s.lower() for s in cv.skills}
    for project in cv.projects:
        skills |= {t.lower() for t in project.technologies}
    return skills


def experience_fit(cv: CVProfile, job: JobRequirements) -> float:
    if not job.min_years_experience:
        return 1.0
    years = cv.years_of_experience or 0.0
    return round(min(1.0, years / job.min_years_experience), 2)


def score_match(cv: CVProfile, job: JobRequirements) -> dict:
    have = candidate_skills(cv)
    required_matched = [s for s in job.required_skills if s.lower() in have]
    required_missing = [s for s in job.required_skills if s.lower() not in have]
    nice_matched = [s for s in job.nice_to_have_skills if s.lower() in have]

    required_cov = len(required_matched) / len(job.required_skills) if job.required_skills else 1.0
    nice_cov = len(nice_matched) / len(job.nice_to_have_skills) if job.nice_to_have_skills else 1.0
    exp_fit = experience_fit(cv, job)

    score = 100 * (WEIGHT_REQUIRED * required_cov + WEIGHT_NICE * nice_cov + WEIGHT_EXPERIENCE * exp_fit)
    return {
        "score": round(score),
        "required_matched": required_matched,
        "required_missing": required_missing,
        "nice_to_have_matched": nice_matched,
        "experience_fit": exp_fit,
    }


def match(cv: CVProfile, job: JobRequirements, complete: Completer) -> MatchResult:
    facts = score_match(cv, job)
    payload = json.dumps(
        {"candidate": cv.model_dump(), "job": job.model_dump(), "computed_facts": facts},
        ensure_ascii=False,
    )
    explanation = extract_structured(payload, MatchExplanation, EXPLAIN_PROMPT, complete)
    return MatchResult(
        **facts,
        summary=explanation.summary,
        strengths=explanation.strengths[:3],
        gaps=explanation.gaps[:3],
    )
