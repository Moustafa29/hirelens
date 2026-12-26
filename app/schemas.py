"""Pydantic models shared by the API and the LLM extraction step."""

from pydantic import BaseModel, Field


class Experience(BaseModel):
    title: str = Field(description="Job title, e.g. 'Junior AI Engineer'")
    company: str
    start: str | None = Field(None, description="Start date as YYYY-MM or YYYY")
    end: str | None = Field(None, description="End date as YYYY-MM, YYYY or 'present'")
    highlights: list[str] = Field(default_factory=list, description="Key achievements, one per item")


class Education(BaseModel):
    degree: str
    institution: str
    graduation_year: int | None = None


class CVProfile(BaseModel):
    """Structured view of a CV. Missing information stays null or empty, never invented."""

    full_name: str
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    languages: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list, description="Technical skills and tools")
    years_of_experience: float | None = Field(
        None, description="Total professional experience in years, excluding internships"
    )
    experience: list[Experience] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
