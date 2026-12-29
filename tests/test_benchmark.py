import json
import sys

import eval.benchmark as bench
from app.schemas import CVProfile, JobRequirements, SkillJudgements


def test_skill_matching_rules():
    assert bench.skills_match("pytorch", "PyTorch")
    assert bench.skills_match("speech-to-text models", "speech-to-text")
    assert bench.skills_match("Kafka", "Apache Kafka")
    assert not bench.skills_match("Go", "MongoDB")
    assert not bench.skills_match("Java", "JavaScript")
    assert bench.skills_match("C++", "C++")


def test_f1_and_invented():
    assert bench.f1(["Python", "SQL"], ["Python", "SQL"]) == 1.0
    assert round(bench.f1(["Python", "Excel"], ["Python", "SQL"]), 2) == 0.5
    assert bench.f1([], []) == 1.0
    assert bench.invented(["Python", "Rust"], "Skills: Python, SQL") == ["Rust"]


def test_cv_cases_come_from_the_generator():
    cases = bench.cv_cases()
    assert len(cases) == 6
    assert "Omar Hassan" in cases[0]["text"] and "FastAPI" in cases[0]["skills"]


def test_benchmark_runs_end_to_end(monkeypatch, tmp_path):
    def fake_completer(model, fallbacks=True):
        def complete(messages, schema):
            if schema is CVProfile:
                return CVProfile(
                    full_name="Omar Hassan",
                    email="omar.hassan@example.com",
                    skills=["Python"],
                    experience=[{"title": "Engineer", "company": "X", "highlights": ["Built APIs"]}],
                ).model_dump_json()
            if schema is JobRequirements:
                return JobRequirements(title="x", required_skills=["Python"], work_model="hybrid").model_dump_json()
            if schema is SkillJudgements:
                items = json.loads(messages[1]["content"])
                return json.dumps({"judgements": [{"id": it["id"], "label": "none"} for it in items]})
            raise AssertionError(schema)

        return complete

    monkeypatch.setattr("app.llm.litellm_completer", fake_completer)
    monkeypatch.setattr(bench, "HERE", tmp_path)
    (tmp_path / "jobs.json").write_text((bench.Path(bench.__file__).parent / "jobs.json").read_text("utf-8"), "utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--models", "fake/model"])
    bench.main()
    [json_path] = (tmp_path / "results").glob("benchmark-*.json")
    [md_path] = (tmp_path / "results").glob("benchmark-*.md")
    results = json.loads(json_path.read_text("utf-8"))
    r = results["fake/model"]
    assert r["cv"]["completed"] == "6/6"
    assert r["job"]["work_model_accuracy"] == 0.5  # 2 of the 4 posts are hybrid
    assert r["judge"]["accuracy"] == round(15 / 45, 3)  # "none" for all: only the 15 none pairs are right
    assert "| fake/model |" in md_path.read_text("utf-8")
