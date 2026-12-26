"""Turns a pasted job post (English or Arabic) into validated JobRequirements."""

from app.llm import Completer, extract_structured
from app.schemas import JobRequirements
from app.services.skills import normalize_skills

SYSTEM_PROMPT = """You extract structured requirements from job posts written in English, Arabic, or both.
Rules:
- Use only what the post says. Never guess or invent.
- required_skills: tools and technologies the post lists as required or expected.
- nice_to_have_skills: anything marked as a plus, preferred, bonus or nice to have.
- Skills are tools, frameworks, languages and platforms (e.g. Python, FastAPI, Docker), not soft skills.
- seniority: intern, junior, mid, senior or lead. Use "junior" for fresh graduates or 0-2 years.
  Use "unknown" if the post gives no signal.
- min_years_experience: the minimum number stated (e.g. "2-5 years" -> 2); null if not stated.
- work_model: on-site, hybrid, remote or unknown.
- responsibilities: short phrases, one per item.
Return JSON that matches the provided schema."""


def parse_job(text: str, complete: Completer) -> JobRequirements:
    job = extract_structured(text, JobRequirements, SYSTEM_PROMPT, complete)
    job.required_skills = normalize_skills(job.required_skills)
    job.nice_to_have_skills = [
        s for s in normalize_skills(job.nice_to_have_skills) if s not in job.required_skills
    ]
    return job
