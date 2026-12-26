"""Turns raw CV text (English or Arabic) into a validated CVProfile."""

from app.llm import Completer, extract_structured
from app.schemas import CVProfile
from app.services.skills import normalize_skills

SYSTEM_PROMPT = """You extract structured data from CVs written in English, Arabic, or both.
Rules:
- Use only information written in the CV. Never guess or invent.
- If a field is missing, use null (or an empty list).
- Keep names and company names as written; translate other values to English.
- Dates: YYYY-MM when the month is known, otherwise YYYY. Use "present" for current roles.
- years_of_experience counts professional roles only, not internships or training programmes.
- skills: tools, frameworks, languages and platforms only (e.g. PyTorch, Docker, SQL).
  Do not list statistical methods or general concepts as skills.
- projects: personal, academic or graduation projects, with the technologies each one used.
Return JSON that matches the provided schema."""


def parse_cv(text: str, complete: Completer) -> CVProfile:
    profile = extract_structured(text, CVProfile, SYSTEM_PROMPT, complete)
    profile.skills = normalize_skills(profile.skills)
    for project in profile.projects:
        project.technologies = normalize_skills(project.technologies)
    return profile
