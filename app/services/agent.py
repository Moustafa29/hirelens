"""Screening agent: a LangGraph loop that decides which candidates to look at, then writes a shortlist.

The fixed pipeline (/jobs/rank) always does the same steps. The agent adapts:
- it searches, and widens the search if too few candidates are strong;
- it opens the profiles of the top and borderline candidates to check the evidence, and skips clear rejects;
- it stops when it can decide, or when it reaches max_steps.

Graph:  agent --(tool calls)--> tools --> agent ... --(done or max_steps)--> report --> END

Guardrails: the agent only acts through three read-only tools, every step is returned as a trace,
the report may only include candidates the agent actually looked at, and scores in the report
always come from the computed match, never from the model.
"""

import json
import logging
import operator
from dataclasses import dataclass
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from app.embeddings import Embedder
from app.llm import Completer, ExtractionError, ProviderUnavailableError, ToolChat, extract_structured
from app.schemas import (
    AgentStep,
    CVProfile,
    JobRequirements,
    ScreeningReport,
    ScreeningResponse,
    ShortlistEntry,
)
from app.services.ranker import rank

log = logging.getLogger("hirelens.agent")

AGENT_PROMPT = """You are a technical recruiter screening stored candidates for the job below.
Work with the tools:
1. Start with search_candidates.
2. If fewer than 2 candidates score 60 or more, call search_candidates once more with a larger top_k.
3. Open the profile of each strong or borderline candidate (score 40 or more) to check the evidence
   behind their matches. Do not open profiles of clear rejects.
4. When you can decide, stop calling tools and reply with a few lines of notes on each candidate
   you would interview, consider, or reject, and why.
Only rely on what the tools return. Never invent candidates, skills or numbers.

Job:
{job}"""

REPORT_PROMPT = """You write the final screening report for a hiring manager.
You get the job, everything the screening agent saw (match results and opened profiles), and its notes.
Rules:
- Include only candidates that appear in "seen". Never invent candidates, skills or numbers.
- verdict: interview (meets the core needs), maybe (real gaps but promising), reject.
- why: one sentence citing concrete evidence from the candidate's data.
- gaps: missing or weak requirements, missing core skills first.
- interview_questions: 2-3 per interview or maybe candidate, probing their gaps or verifying their strongest
  claims; none for rejects.
- Order the shortlist best first.
Return JSON that matches the provided schema."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_candidates",
            "description": "Rank stored candidates for the job (hybrid search, then skill matching). "
            "Returns score, matched, partial and missing skills for the top candidates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "top_k": {"type": "integer", "description": "How many candidates to return (1-15)"},
                },
                "required": ["top_k"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_candidate_profile",
            "description": "A candidate's roles, skills, projects and achievements.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "integer"}},
                "required": ["candidate_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_match_evidence",
            "description": "For a candidate already returned by search_candidates: the CV text behind each "
            "non-exact skill match, and why it was credited.",
            "parameters": {
                "type": "object",
                "properties": {"candidate_id": {"type": "integer"}},
                "required": ["candidate_id"],
            },
        },
    },
]


def merge(left: dict, right: dict) -> dict:
    """Merge what the agent has seen, per candidate."""
    out = {k: dict(v) for k, v in left.items()}
    for key, value in right.items():
        out.setdefault(key, {}).update(value)
    return out


class ScreenState(TypedDict):
    job: JobRequirements
    messages: Annotated[list[dict], operator.add]
    steps: Annotated[list[dict], operator.add]
    seen: Annotated[dict, merge]  # candidate id -> {"match": ..., "profile": ...}
    rounds: int
    report: ScreeningReport | None
    stopped_early: bool
    report_source: str


@dataclass
class AgentDeps:
    store: object
    embed: Embedder
    complete: Completer
    chat: ToolChat


def profile_summary(cv: CVProfile) -> dict:
    return {
        "full_name": cv.full_name,
        "years_of_experience": cv.years_of_experience,
        "roles": [f"{r.title} at {r.company} ({r.start} to {r.end or 'present'})" for r in cv.experience],
        "skills": cv.skills,
        "projects": [{"name": p.name, "technologies": p.technologies} for p in cv.projects],
        "highlights": [h for r in cv.experience for h in r.highlights][:6]
        + [h for p in cv.projects for h in p.highlights][:4],
    }


def computed_report(seen: dict) -> ScreeningReport:
    """A shortlist from the computed matches alone, for when no model can write the report."""
    entries = []
    for cid, data in seen.items():
        m = data.get("match")
        if not m:
            continue
        if m["score"] >= 70 and not m["core_missing"]:
            verdict = "interview"
        elif m["score"] >= 45:
            verdict = "maybe"
        else:
            verdict = "reject"
        matched = ", ".join(m["required_matched"]) or "none of the required skills"
        entries.append(
            ShortlistEntry(
                candidate_id=int(cid),
                verdict=verdict,
                why=f"Matches {matched}.",
                gaps=list(dict.fromkeys(m["core_missing"] + m["required_missing"])),
            )
        )
    entries.sort(key=lambda e: -seen[str(e.candidate_id)]["match"]["score"])
    return ScreeningReport(
        summary="The AI model was unavailable for the final write-up, so this shortlist comes from the computed "
        "scores alone: verdicts follow the score and missing core skills, with no interview questions.",
        shortlist=entries,
    )


def build_graph(deps: AgentDeps, max_steps: int):
    def run_tool(name: str, args: dict, state: ScreenState) -> tuple[dict, dict]:
        """Returns (result for the model, updates to `seen`)."""
        job, seen = state["job"], state["seen"]
        if name == "search_candidates":
            top_k = max(1, min(int(args.get("top_k", 5)), 15))
            ranked = rank(job, deps.store, deps.embed, deps.complete, top_k=top_k)
            updates = {str(c.id): {"match": c.model_dump()} for c in ranked}
            result = [
                {
                    "candidate_id": c.id,
                    "full_name": c.full_name,
                    "score": c.score,
                    "matched": c.required_matched,
                    "partial": c.required_partial,
                    "missing": c.required_missing,
                    "core_missing": c.core_missing,
                }
                for c in ranked
            ]
            return {"candidates": result}, updates
        if name == "get_candidate_profile":
            cid = int(args["candidate_id"])
            cv = deps.store.get(cid)
            if cv is None:
                return {"error": f"No candidate with id {cid}"}, {}
            summary = profile_summary(cv)
            return summary, {str(cid): {"profile": summary}}
        if name == "get_match_evidence":
            cid = str(int(args["candidate_id"]))
            if "match" not in seen.get(cid, {}):
                return {"error": "Search for candidates first; this candidate has no match result yet."}, {}
            m = seen[cid]["match"]
            return {"evidence": m["semantic_evidence"], "matching_method": m["matching_method"]}, {}
        return {"error": f"Unknown tool {name}"}, {}

    def agent(state: ScreenState) -> dict:
        try:
            message = deps.chat(state["messages"], TOOLS)
        except ProviderUnavailableError:
            if not state["seen"]:
                raise  # nothing gathered yet: the request fails cleanly
            # Keep the work done so far: go to the report with what the agent has seen
            log.warning("Model failed mid-screening; writing the report from what was gathered")
            message = {"role": "assistant", "content": ""}
        return {"messages": [message]}

    def tools(state: ScreenState) -> dict:
        calls = state["messages"][-1].get("tool_calls") or []
        replies, steps, seen_updates = [], [], {}
        view = {**state, "seen": dict(state["seen"])}
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"].get("arguments") or "{}")
                result, updates = run_tool(name, args, view)
            except (ValueError, KeyError, TypeError) as err:
                args, result, updates = {}, {"error": f"Bad arguments: {err}"}, {}
            view["seen"] = merge(view["seen"], updates)
            seen_updates = merge(seen_updates, updates)
            content = json.dumps(result, ensure_ascii=False, default=str)
            replies.append({"role": "tool", "tool_call_id": call.get("id", ""), "name": name, "content": content})
            steps.append({"tool": name, "arguments": args, "result_preview": content[:300]})
            log.info("Agent called %s(%s)", name, args)
        return {"messages": replies, "steps": steps, "seen": seen_updates, "rounds": state["rounds"] + 1}

    def route(state: ScreenState) -> str:
        wants_tools = bool(state["messages"][-1].get("tool_calls"))
        return "tools" if wants_tools and state["rounds"] < max_steps else "report"

    def report(state: ScreenState) -> dict:
        seen = state["seen"]
        payload = json.dumps(
            {
                "job": state["job"].model_dump(),
                "seen": seen,
                "agent_notes": state["messages"][-1].get("content") or "",
            },
            ensure_ascii=False,
            default=str,
        )

        def check(r: ScreeningReport) -> str | None:
            unknown = [e.candidate_id for e in r.shortlist if str(e.candidate_id) not in seen]
            if unknown:
                return f"Candidates {unknown} were never looked at. Only include ids from 'seen': {sorted(seen)}."
            return None

        source = "llm"
        try:
            result = extract_structured(payload, ScreeningReport, REPORT_PROMPT, deps.complete, check=check)
        except (ProviderUnavailableError, ExtractionError) as err:
            # The expensive part (search, judging, profiles) is done: don't throw it away
            log.warning(
                "Report model unavailable (%s); building the shortlist from computed scores", type(err).__name__
            )
            result, source = computed_report(seen), "computed"
        for entry in result.shortlist:  # facts come from the system, not the model
            match = seen[str(entry.candidate_id)].get("match")
            profile = seen[str(entry.candidate_id)].get("profile")
            if match:
                entry.score = match["score"]
                entry.full_name = match["full_name"]
            elif profile:
                entry.full_name = profile["full_name"]
        stopped = bool(state["messages"][-1].get("tool_calls"))
        return {"report": result, "stopped_early": stopped, "report_source": source}

    graph = StateGraph(ScreenState)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("report", report)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, {"tools": "tools", "report": "report"})
    graph.add_edge("tools", "agent")
    graph.add_edge("report", END)
    return graph.compile()


def screen(job: JobRequirements, deps: AgentDeps, max_steps: int = 6) -> ScreeningResponse:
    graph = build_graph(deps, max_steps)
    job_text = json.dumps(job.model_dump(), ensure_ascii=False)
    initial: ScreenState = {
        "job": job,
        "messages": [
            {"role": "system", "content": AGENT_PROMPT.format(job=job_text)},
            {"role": "user", "content": "Screen the stored candidates for this job."},
        ],
        "steps": [],
        "seen": {},
        "rounds": 0,
        "report": None,
        "stopped_early": False,
        "report_source": "llm",
    }
    final = graph.invoke(initial, {"recursion_limit": 2 * max_steps + 5})
    return ScreeningResponse(
        job=job,
        report=final["report"],
        steps=[AgentStep(**s) for s in final["steps"]],
        stopped_early=final["stopped_early"],
        report_source=final["report_source"],
    )
