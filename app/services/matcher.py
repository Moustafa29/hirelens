"""CV-to-job matching.

Each job skill is matched in steps:
1. Exact name (after normalisation), against CV skills and project technologies.
2. Retrieve: embeddings find the CV texts (skills, technologies, highlights) most related to each
   remaining skill.
3. Judge: one LLM call labels each skill strong, partial or none, citing only the retrieved texts.
   Embeddings alone measure relatedness, not equivalence, so they are not trusted to decide
   (see eval/calibrate.py). Strong earns full credit, partial half credit.

The score is computed in code so it is consistent, explainable and testable.
The LLM writes the explanation from the computed facts, so it cannot invent new ones.
If a provider is down, matching degrades: judge -> similarity thresholds -> exact names.
"""

import json
import logging
import os

from app.embeddings import Embedder, cosine
from app.llm import Completer, ExtractionError, ProviderUnavailableError, extract_structured
from app.schemas import CVProfile, JobRequirements, JudgeItem, MatchExplanation, MatchResult, SkillEvidence
from app.services.skill_judge import judge

log = logging.getLogger("hirelens.matcher")

WEIGHT_REQUIRED = 0.70
WEIGHT_NICE = 0.15
WEIGHT_EXPERIENCE = 0.15
TOP_K = 3  # CV texts retrieved per skill for the judge
CORE_WEIGHT = 2.0  # a core skill counts as much as two ordinary required skills

EXPLAIN_PROMPT = """You explain how well a candidate fits a job, for a busy recruiter.
You get the candidate profile, the job requirements, and facts already computed by the system:
exact matches, partial matches (related experience, not the exact tool, with the CV evidence),
missing skills, missing core skills (central to the role, weighted double), experience fit and
the score. Rules:
- Base every statement on the given data. Never invent skills, roles or numbers.
- Do not change or recompute the score.
- Describe a partial match as related experience, never as having the exact skill.
- strengths: up to 3, each pointing to concrete evidence (a role, project or result).
- gaps: up to 3, the most important missing or weak requirements; missing core skills first.
- summary: two plain sentences.
Return JSON that matches the provided schema."""


def thresholds() -> tuple[float, float]:
    """Similarity for full and half credit, used only when the judge is unavailable."""
    return float(os.getenv("SEMANTIC_STRONG", "0.79")), float(os.getenv("SEMANTIC_PARTIAL", "0.63"))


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


# ---------- Semantic matching ----------

Retrieved = dict[str, list[tuple[str, float]]]


def retrieve(skills: list[str], evidence: list[str], embed: Embedder, k: int = TOP_K) -> Retrieved:
    """The k most similar CV texts for each skill, best first."""
    vectors = embed(skills + evidence)
    skill_vecs, evidence_vecs = vectors[: len(skills)], vectors[len(skills) :]
    out = {}
    for skill, vec in zip(skills, skill_vecs, strict=True):
        ranked = sorted(
            ((t, cosine(vec, e)) for t, e in zip(evidence, evidence_vecs, strict=True)), key=lambda x: -x[1]
        )
        out[skill] = ranked[:k]
        log.info("Best evidence for %r: %.3f %r", skill, ranked[0][1], ranked[0][0][:80])
    return out


def threshold_credit(retrieved: Retrieved) -> dict[str, SkillEvidence]:
    strong, partial = thresholds()
    credited = {}
    for skill, ranked in retrieved.items():
        text, sim = ranked[0]
        if sim >= partial:
            credited[skill] = SkillEvidence(
                skill=skill, evidence=text, similarity=round(sim, 3), credit=1.0 if sim >= strong else 0.5
            )
    return credited


JUDGE_BATCH = 60  # judgements per LLM call; larger batches are split


def judge_many(batches: list[Retrieved], complete: Completer) -> list[dict[str, SkillEvidence]]:
    """Judge the skills of several candidates together, in as few LLM calls as possible."""
    items, index = [], []
    for b, retrieved in enumerate(batches):
        for skill, ranked in retrieved.items():
            items.append(JudgeItem(id=len(items), skill=skill, candidates=[t for t, _ in ranked]))
            index.append((b, skill))
    verdicts = {}
    for start in range(0, len(items), JUDGE_BATCH):
        verdicts.update(judge(items[start : start + JUDGE_BATCH], complete))

    out: list[dict[str, SkillEvidence]] = [{} for _ in batches]
    for i, (b, skill) in enumerate(index):
        v = verdicts[i]
        if v.label == "none":
            continue
        out[b][skill] = SkillEvidence(
            skill=skill,
            evidence=v.evidence,
            similarity=round(dict(batches[b][skill])[v.evidence], 3),
            credit=1.0 if v.label == "strong" else 0.5,
            reason=v.reason,
        )
    return out


def unmatched_skills(cv: CVProfile, job: JobRequirements) -> list[str]:
    have = candidate_skills(cv)
    return [s for s in dict.fromkeys(job.required_skills + job.nice_to_have_skills) if s.lower() not in have]


def prepare(cv: CVProfile, job: JobRequirements, embed: Embedder | None) -> tuple[Retrieved | None, str]:
    """Retrieve CV evidence for every skill without an exact match. Returns (retrieved, method so far)."""
    skills, evidence = unmatched_skills(cv, job), evidence_texts(cv)
    if not skills or not evidence or not embed:
        return None, "exact"
    try:
        return retrieve(skills, evidence, embed), "embeddings"
    except ProviderUnavailableError:
        log.warning("Embeddings unavailable; matching on exact names only")
        return None, "exact"


def credit_all(
    prepared: list[tuple[Retrieved | None, str]], complete: Completer | None
) -> list[tuple[dict[str, SkillEvidence], str]]:
    """Credit for several candidates: one batched judge call, or thresholds if the judge is down."""
    results: list[tuple[dict[str, SkillEvidence], str]] = [({}, method) for _, method in prepared]
    todo = [i for i, (retrieved, _) in enumerate(prepared) if retrieved]
    if not todo:
        return results
    if complete:
        try:
            judged = judge_many([prepared[i][0] for i in todo], complete)
            for i, credited in zip(todo, judged, strict=True):
                results[i] = (credited, "embeddings+llm_judge")
            return results
        except (ProviderUnavailableError, ExtractionError) as err:
            log.warning("Skill judge unavailable (%s); using similarity thresholds", type(err).__name__)
    for i in todo:
        results[i] = (threshold_credit(prepared[i][0]), "embeddings")
    return results


# ---------- Scoring ----------


def compute_score(cv: CVProfile, job: JobRequirements, credited: dict[str, SkillEvidence], method: str) -> dict:
    have = candidate_skills(cv)
    unmatched = unmatched_skills(cv, job)
    core = set(job.core_skills)

    def credit(skill: str) -> float:
        if skill.lower() in have:
            return 1.0
        return credited[skill].credit if skill in credited else 0.0

    def split(skills: list[str], weighted: bool) -> dict:
        exact = [s for s in skills if s.lower() in have]
        rest = [s for s in skills if s.lower() not in have]
        weight = {s: CORE_WEIGHT if weighted and s in core else 1.0 for s in skills}
        total = sum(weight.values())
        return {
            "matched": exact + [s for s in rest if s in credited and credited[s].credit == 1.0],
            "partial": [s for s in rest if s in credited and credited[s].credit < 1.0],
            "missing": [s for s in rest if s not in credited],
            "coverage": sum(weight[s] * credit(s) for s in skills) / total if skills else 1.0,
        }

    required, nice = split(job.required_skills, weighted=True), split(job.nice_to_have_skills, weighted=False)
    exp_fit = experience_fit(cv, job)
    score = 100 * (
        WEIGHT_REQUIRED * required["coverage"] + WEIGHT_NICE * nice["coverage"] + WEIGHT_EXPERIENCE * exp_fit
    )
    return {
        "score": round(score),
        "required_matched": required["matched"],
        "required_partial": required["partial"],
        "required_missing": required["missing"],
        "core_missing": [s for s in job.core_skills if credit(s) < 1.0],
        "nice_to_have_matched": nice["matched"],
        "nice_to_have_partial": nice["partial"],
        "semantic_evidence": [credited[s] for s in unmatched if s in credited],
        "matching_method": method,
        "experience_fit": exp_fit,
    }


def score_many(
    cvs: list[CVProfile], job: JobRequirements, embed: Embedder | None = None, complete: Completer | None = None
) -> list[dict]:
    """Score several candidates for one job with a single judge call for all of them."""
    credits = credit_all([prepare(cv, job, embed) for cv in cvs], complete)
    return [compute_score(cv, job, c, m) for cv, (c, m) in zip(cvs, credits, strict=True)]


def score_match(
    cv: CVProfile, job: JobRequirements, embed: Embedder | None = None, complete: Completer | None = None
) -> dict:
    return score_many([cv], job, embed, complete)[0]


def match(cv: CVProfile, job: JobRequirements, complete: Completer, embed: Embedder | None = None) -> MatchResult:
    facts = score_match(cv, job, embed, complete)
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
