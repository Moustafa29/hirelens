"""Pydantic models shared by the API and the LLM extraction step."""

from typing import Literal

from pydantic import BaseModel, Field

# ---------- CVs ----------


class Experience(BaseModel):
    title: str = Field(description="Job title, e.g. 'Junior AI Engineer'")
    company: str
    start: str | None = Field(None, description="Start date as YYYY-MM or YYYY")
    end: str | None = Field(None, description="End date as YYYY-MM, YYYY or 'present'")
    highlights: list[str] = Field(default_factory=list, description="Key achievements, one per item")


class Project(BaseModel):
    name: str
    description: str | None = Field(None, description="One sentence on what the project does")
    technologies: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list, description="Results or notable details")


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
    skills: list[str] = Field(
        default_factory=list, description="Tools, frameworks and languages only, not statistical methods"
    )
    years_of_experience: float | None = Field(
        None, description="Total professional experience in years, excluding internships"
    )
    experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)


# ---------- Job descriptions ----------

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]
WorkModel = Literal["on-site", "hybrid", "remote", "unknown"]


class JobRequirements(BaseModel):
    """Structured view of a job post."""

    title: str
    company: str | None = None
    location: str | None = None
    work_model: WorkModel = "unknown"
    seniority: Seniority = "unknown"
    min_years_experience: float | None = Field(None, description="Minimum years asked for, if stated")
    required_skills: list[str] = Field(default_factory=list, description="Must-have tools and technologies")
    core_skills: list[str] = Field(
        default_factory=list,
        description="Up to 3 required skills central to the role: in the job title, or stressed as strong/hands-on",
    )
    nice_to_have_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list, description="Short phrases, one per item")


class JobText(BaseModel):
    text: str = Field(min_length=30, description="The full job post, pasted as plain text")


# ---------- Matching ----------


class MatchRequest(BaseModel):
    cv: CVProfile
    job: JobRequirements


class MatchExplanation(BaseModel):
    """What the LLM writes. Scores are computed in code, never by the model."""

    summary: str = Field(description="Two sentences on overall fit, for a recruiter")
    strengths: list[str] = Field(default_factory=list, description="Up to 3, each tied to CV evidence")
    gaps: list[str] = Field(default_factory=list, description="Up to 3 missing or weak requirements")


MatchLabel = Literal["strong", "partial", "none"]


class JudgeItem(BaseModel):
    id: int
    skill: str
    candidates: list[str] = Field(description="CV texts retrieved by embeddings for this skill")


class SkillJudgement(BaseModel):
    id: int
    label: MatchLabel
    evidence: str | None = Field(default=None, description="The candidate text that shows the skill, copied exactly")
    reason: str = Field(default="", description="A few words on why")


class SkillJudgements(BaseModel):
    judgements: list[SkillJudgement]


class SkillEvidence(BaseModel):
    """A job skill credited by meaning rather than by exact name, and the CV text that earned it."""

    skill: str
    evidence: str
    similarity: float
    credit: float = Field(description="1.0 strong match, 0.5 partial (related experience)")
    reason: str = ""


class MatchResult(BaseModel):
    score: int = Field(ge=0, le=100)
    required_matched: list[str]
    required_partial: list[str] = Field(default_factory=list)
    required_missing: list[str]
    core_missing: list[str] = Field(default_factory=list, description="Core skills not fully matched")
    nice_to_have_matched: list[str]
    nice_to_have_partial: list[str] = Field(default_factory=list)
    semantic_evidence: list[SkillEvidence] = Field(
        default_factory=list, description="Why each non-exact match was credited"
    )
    matching_method: Literal["exact", "embeddings", "embeddings+llm_judge"] = Field(
        description="How non-exact skills were judged; falls back step by step if a provider is down"
    )
    experience_fit: float = Field(ge=0, le=1, description="1.0 means the minimum years are met")
    summary: str
    strengths: list[str]
    gaps: list[str]


# ---------- Candidates and ranking ----------


class CandidateOut(BaseModel):
    id: int
    created: bool = Field(description="False if this exact PDF was already stored (no LLM call made)")
    profile: CVProfile


class CandidateSummary(BaseModel):
    id: int
    full_name: str | None
    email: str | None
    skills: int


class RankRequest(BaseModel):
    text: str = Field(min_length=30, description="The full job post, pasted as plain text")
    top_k: int = Field(default=5, ge=1, le=20, description="How many candidates to rerank and return")
    shortlist: int = Field(default=20, ge=1, le=200, description="How many each retriever returns before fusion")
    use_judge: bool = Field(default=True, description="Rerank with the LLM judge (one call per candidate)")


class RankedCandidate(BaseModel):
    id: int
    full_name: str | None
    score: int
    retrieval_rank: int = Field(description="Position after hybrid retrieval, before reranking")
    rrf_score: float
    found_by: list[str] = Field(description="Which retrievers found this candidate: semantic, keyword")
    required_matched: list[str]
    required_partial: list[str]
    required_missing: list[str]
    core_missing: list[str] = Field(default_factory=list)
    nice_to_have_matched: list[str] = Field(default_factory=list)
    nice_to_have_partial: list[str] = Field(default_factory=list)
    semantic_evidence: list[SkillEvidence] = Field(default_factory=list)
    matching_method: str


class RankResponse(BaseModel):
    job: JobRequirements
    candidates: list[RankedCandidate]


# ---------- Screening agent ----------


class ShortlistEntry(BaseModel):
    candidate_id: int
    full_name: str | None = None
    score: int = Field(default=0, description="Filled in by the system from the computed match")
    verdict: Literal["interview", "maybe", "reject"]
    why: str = Field(description="One sentence, citing concrete evidence from the CV")
    gaps: list[str] = Field(default_factory=list, description="Missing or weak requirements, most important first")
    interview_questions: list[str] = Field(
        default_factory=list, description="2-3 questions that probe the gaps or verify the strongest claims"
    )


class ScreeningReport(BaseModel):
    summary: str = Field(description="Two or three sentences for the hiring manager")
    shortlist: list[ShortlistEntry]


class AgentStep(BaseModel):
    tool: str
    arguments: dict
    result_preview: str


class ScreenRequest(BaseModel):
    text: str = Field(min_length=30, description="The full job post, pasted as plain text")
    max_steps: int = Field(default=6, ge=1, le=12, description="Most rounds of tool calls before the agent must decide")


class ScreeningResponse(BaseModel):
    job: JobRequirements
    report: ScreeningReport
    steps: list[AgentStep] = Field(description="Every tool call the agent made, in order")
    stopped_early: bool = Field(description="True if the agent hit max_steps before finishing")
    report_source: Literal["llm", "computed"] = Field(
        default="llm",
        description="computed: the model failed after the agent gathered data, so the shortlist was built "
        "from the computed scores alone (no interview questions)",
    )
