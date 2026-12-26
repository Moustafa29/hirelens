"""Turns raw CV text (English or Arabic) into a validated CVProfile."""

from app.llm import Completer, extract_structured
from app.schemas import CVProfile

SYSTEM_PROMPT = """You extract structured data from CVs written in English, Arabic, or both.
Rules:
- Use only information written in the CV. Never guess or invent.
- If a field is missing, use null (or an empty list).
- Keep names and company names as written; translate other values to English.
- Dates: YYYY-MM when the month is known, otherwise YYYY. Use "present" for current roles.
- years_of_experience counts professional roles only, not internships or training programmes.
Return JSON that matches the provided schema."""


def parse_cv(text: str, complete: Completer) -> CVProfile:
    return extract_structured(text, CVProfile, SYSTEM_PROMPT, complete)
