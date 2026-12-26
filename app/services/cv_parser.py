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


MIN_TEXT_FOR_FULL_CV = 800  # characters; shorter texts may genuinely list no skills


def completeness_check(text: str):
    """Reject a parse that dropped most of a real CV (seen with weaker fallback models)."""

    def check(profile: CVProfile) -> str | None:
        if len(text) < MIN_TEXT_FOR_FULL_CV:
            return None
        missing = []
        if not profile.skills:
            missing.append("skills")
        if profile.experience and not any(e.highlights for e in profile.experience):
            missing.append("experience highlights")
        if missing:
            return (
                f"Your output has no {' and no '.join(missing)}, but the CV text contains them. "
                "Extract every field the CV states, including skills, highlights, projects and location."
            )
        return None

    return check


def parse_cv(text: str, complete: Completer) -> CVProfile:
    profile = extract_structured(text, CVProfile, SYSTEM_PROMPT, complete, check=completeness_check(text))
    profile.skills = normalize_skills(profile.skills)
    for project in profile.projects:
        project.technologies = normalize_skills(project.technologies)
    return profile
