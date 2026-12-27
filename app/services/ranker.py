"""Rank stored candidates against one job.

Stage 1, hybrid retrieval (cheap, over every candidate):
  - semantic: pgvector cosine search between the job and each CV embedding
  - keyword: PostgreSQL full-text search for the job's skills
  The two rankings are fused with reciprocal rank fusion (RRF), which needs no score tuning.
Stage 2, rerank (precise, top candidates only): the full skill matcher, with one batched LLM judge
call for all of them.
"""

import hashlib
import logging

from app.embeddings import Embedder
from app.llm import Completer
from app.schemas import CVProfile, JobRequirements, RankedCandidate
from app.services.matcher import score_many

log = logging.getLogger("hirelens.ranker")

RRF_K = 60  # standard constant from the RRF paper; damps the weight of top ranks


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def cv_hash(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def cv_search_text(cv: CVProfile) -> str:
    """What a CV is searched and embedded by: roles, skills, technologies and achievements."""
    parts = [f"{r.title} at {r.company}" for r in cv.experience if r.title]
    parts += cv.skills
    for project in cv.projects:
        parts += [project.name, *project.technologies, *project.highlights]
    for role in cv.experience:
        parts += role.highlights
    return "\n".join(p for p in parts if p)


def job_search_text(job: JobRequirements) -> str:
    parts = [job.title or ""]
    if job.core_skills:
        parts.append("Core: " + ", ".join(job.core_skills))
    parts.append("Required: " + ", ".join(job.required_skills))
    if job.nice_to_have_skills:
        parts.append("Nice to have: " + ", ".join(job.nice_to_have_skills))
    parts += job.responsibilities
    return "\n".join(p for p in parts if p)


def keyword_query(job: JobRequirements) -> str:
    """Web-search syntax for full-text search: each skill as a quoted phrase, joined by OR."""
    skills = [s.replace('"', " ").strip() for s in job.required_skills + job.nice_to_have_skills]
    return " OR ".join(f'"{s}"' for s in dict.fromkeys(skills) if s)


def rank(
    job: JobRequirements,
    store,
    embed: Embedder,
    complete: Completer | None,
    top_k: int = 5,
    shortlist: int = 20,
) -> list[RankedCandidate]:
    semantic = store.vector_search(embed([job_search_text(job)])[0], shortlist)
    keyword = store.text_search(keyword_query(job), shortlist) if keyword_query(job) else []
    fused = rrf([semantic, keyword])[:top_k]
    log.info("Retrieved %d semantic, %d keyword, reranking %d", len(semantic), len(keyword), len(fused))

    cvs = [store.get(candidate_id) for candidate_id, _ in fused]
    all_facts = score_many(cvs, job, embed, complete)  # one judge call for all candidates

    ranked = []
    for position, ((candidate_id, fused_score), cv, facts) in enumerate(zip(fused, cvs, all_facts, strict=True), 1):
        ranked.append(
            RankedCandidate(
                id=candidate_id,
                full_name=cv.full_name,
                score=facts["score"],
                retrieval_rank=position,
                rrf_score=round(fused_score, 5),
                found_by=[name for name, ids in (("semantic", semantic), ("keyword", keyword)) if candidate_id in ids],
                required_matched=facts["required_matched"],
                required_partial=facts["required_partial"],
                required_missing=facts["required_missing"],
                core_missing=facts["core_missing"],
                nice_to_have_matched=facts["nice_to_have_matched"],
                nice_to_have_partial=facts["nice_to_have_partial"],
                semantic_evidence=facts["semantic_evidence"],
                matching_method=facts["matching_method"],
            )
        )
    return sorted(ranked, key=lambda c: (-c.score, c.retrieval_rank))
