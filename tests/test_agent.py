import json

from fastapi.testclient import TestClient

from app.main import app, get_completer, get_embedder, get_store, get_tool_chat
from app.schemas import JobRequirements, ScreeningReport, SkillJudgements
from app.services.agent import AgentDeps, screen
from tests.test_matcher import fake_embedder
from tests.test_ranker import JOB, PROFILES, FakeStore


def tool_call(name: str, args: dict, call_id: str = "c1") -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


def scripted_chat(replies: list[dict]):
    """Fake model that plays back the given assistant messages and records what it was sent."""
    seen = []

    def chat(messages, tools):
        seen.append(list(messages))
        return replies[len(seen) - 1]

    chat.seen = seen
    return chat


def report_completer(report: dict):
    def complete(messages, schema):
        if schema is SkillJudgements:
            items = json.loads(messages[1]["content"])
            return json.dumps({"judgements": [{"id": it["id"], "label": "none"} for it in items]})
        if schema is ScreeningReport:
            return json.dumps(report)
        raise AssertionError(schema)

    return complete


REPORT = {
    "summary": "One strong candidate.",
    "shortlist": [
        {"candidate_id": 1, "score": 5, "verdict": "interview", "why": "Has all skills.", "interview_questions": ["Q"]},
        {"candidate_id": 2, "verdict": "maybe", "why": "Python only.", "gaps": ["FastAPI"]},
    ],
}


def deps(chat, report=REPORT) -> AgentDeps:
    store = FakeStore(PROFILES, semantic=[1, 2, 3], keyword=[1])
    return AgentDeps(store=store, embed=fake_embedder({}), complete=report_completer(report), chat=chat)


def test_agent_searches_opens_profile_and_reports():
    chat = scripted_chat(
        [
            tool_call("search_candidates", {"top_k": 3}),
            tool_call("get_candidate_profile", {"candidate_id": 1}, "c2"),
            {"role": "assistant", "content": "Interview Strong; maybe Partial."},
        ]
    )
    result = screen(JOB, deps(chat))
    assert [s.tool for s in result.steps] == ["search_candidates", "get_candidate_profile"]
    assert result.stopped_early is False
    first = result.report.shortlist[0]
    # Score and name come from the computed match, not from the model (which said 5)
    assert (first.full_name, first.score) == ("Strong", 100)
    # The tool result was sent back to the model with the matching call id
    tool_msgs = [m for m in chat.seen[1] if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "c1"
    assert json.loads(tool_msgs[0]["content"])["candidates"][0]["full_name"] == "Strong"


def test_agent_stops_at_max_steps():
    chat = scripted_chat([tool_call("search_candidates", {"top_k": 3})] * 5)
    result = screen(JOB, deps(chat), max_steps=2)
    assert len(result.steps) == 2
    assert result.stopped_early is True


def test_tool_errors_are_returned_to_the_model_not_raised():
    chat = scripted_chat(
        [
            tool_call("get_match_evidence", {"candidate_id": 1}),
            tool_call("get_candidate_profile", {"candidate_id": 99}, "c2"),
            tool_call("delete_everything", {}, "c3"),
            tool_call("search_candidates", {"top_k": 3}, "c4"),
            {"role": "assistant", "content": "done"},
        ]
    )
    result = screen(JOB, deps(chat))
    previews = [s.result_preview for s in result.steps]
    assert "Search for candidates first" in previews[0]
    assert "No candidate with id 99" in previews[1]
    assert "Unknown tool" in previews[2]


def test_report_cannot_include_candidates_the_agent_never_saw():
    invented = {"summary": "x", "shortlist": [{"candidate_id": 42, "verdict": "interview", "why": "?"}]}
    honest = {"summary": "x", "shortlist": [{"candidate_id": 1, "verdict": "interview", "why": "ok"}]}
    replies = iter([invented, honest])

    def complete(messages, schema):
        if schema is SkillJudgements:
            items = json.loads(messages[1]["content"])
            return json.dumps({"judgements": [{"id": it["id"], "label": "none"} for it in items]})
        return json.dumps(next(replies))

    chat = scripted_chat([tool_call("search_candidates", {"top_k": 3}), {"role": "assistant", "content": "done"}])
    d = deps(chat)
    d.complete = complete
    result = screen(JOB, d)
    assert [e.candidate_id for e in result.report.shortlist] == [1]


def test_screen_endpoint():
    chat = scripted_chat([tool_call("search_candidates", {"top_k": 2}), {"role": "assistant", "content": "done"}])
    base = report_completer(REPORT)

    def complete(messages, schema):
        return JOB.model_dump_json() if schema is JobRequirements else base(messages, schema)

    app.dependency_overrides[get_store] = lambda: FakeStore(PROFILES, semantic=[1, 2], keyword=[])
    app.dependency_overrides[get_completer] = lambda: complete
    app.dependency_overrides[get_tool_chat] = lambda: chat
    app.dependency_overrides[get_embedder] = lambda: fake_embedder({})
    response = TestClient(app).post("/agent/screen", json={"text": "Backend Engineer. Python, FastAPI and PostgreSQL."})
    assert response.status_code == 200
    body = response.json()
    assert body["steps"][0]["tool"] == "search_candidates"
    assert body["report"]["shortlist"][0]["full_name"] == "Strong"


def test_report_model_failure_keeps_the_work_as_a_computed_shortlist():
    from app.llm import ProviderUnavailableError

    base = report_completer(REPORT)

    def complete(messages, schema):
        if schema is ScreeningReport:
            raise ProviderUnavailableError("busy")
        return base(messages, schema)

    chat = scripted_chat([tool_call("search_candidates", {"top_k": 3}), {"role": "assistant", "content": "done"}])
    d = deps(chat)
    d.complete = complete
    result = screen(JOB, d)
    assert result.report_source == "computed"
    by_name = {e.full_name: e for e in result.report.shortlist}
    assert by_name["Strong"].verdict == "interview" and by_name["Strong"].score == 100
    assert by_name["Weak"].verdict == "reject"
    assert [e.full_name for e in result.report.shortlist][0] == "Strong"  # best first


def test_agent_model_failure_after_search_still_reports():
    from app.llm import ProviderUnavailableError

    replies = iter([tool_call("search_candidates", {"top_k": 3})])

    def chat(messages, tools):
        try:
            return next(replies)
        except StopIteration:
            raise ProviderUnavailableError("busy") from None

    result = screen(JOB, deps(chat))
    assert [s.tool for s in result.steps] == ["search_candidates"]
    assert result.report.shortlist  # the search results were not thrown away


def test_agent_model_failure_before_any_work_fails_cleanly():
    import pytest

    from app.llm import ProviderUnavailableError

    def chat(messages, tools):
        raise ProviderUnavailableError("busy")

    with pytest.raises(ProviderUnavailableError):
        screen(JOB, deps(chat))
