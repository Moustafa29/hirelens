"""Benchmark LLMs on HireLens tasks: accuracy, latency and cost per model.

Run from the project root:
    python -m eval.benchmark                                  # LLM_MODEL and LLM_FALLBACK_MODELS
    python -m eval.benchmark --models gemini/a,gemini/b       # any LiteLLM model names
    python -m eval.benchmark --tasks cv,job                   # a subset of: cv, job, judge

Tasks and labels (no model is used to grade another):
- cv:    the 6 fictional sample CVs, rendered to PDF and parsed. Labels come from the generator itself.
         Skill recall (listed skills found), invented skills (returned skills that appear nowhere in the
         CV text), name and email exact, number of roles exact.
- job:   4 labelled job posts in eval/jobs.json, one in Arabic. F1 for required and nice-to-have skills,
         accuracy for work model and minimum years.
- judge: the 45 labelled skill pairs from eval/skill_pairs.csv. Accuracy and false credit.
Each model runs alone (no fallback). Latency and cost come from the usage tracker.
Writes eval/results/benchmark-<date-time>.json and .md, one pair per run.
"""

import argparse
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent


# ---------- Scoring helpers ----------


def _norm(skill: str) -> str:
    from app.services.skills import normalize_skill

    return normalize_skill(skill).lower()


def skills_match(predicted: str, label: str) -> bool:
    """Same skill after normalisation, or one name contains the other as whole words
    ("speech-to-text" in "speech-to-text models", but not "Java" in "JavaScript" or "Go" in "MongoDB")."""
    a, b = _norm(predicted), _norm(label)
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    return re.search(rf"(?<![a-z0-9]){re.escape(shorter)}(?![a-z0-9])", longer) is not None


def matched_count(predicted: list[str], labels: list[str]) -> int:
    remaining = list(predicted)
    hits = 0
    for label in labels:
        for i, p in enumerate(remaining):
            if skills_match(p, label):
                hits += 1
                del remaining[i]
                break
    return hits


def f1(predicted: list[str], labels: list[str]) -> float:
    if not predicted and not labels:
        return 1.0
    hits = matched_count(predicted, labels)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(labels) if labels else 0.0
    return 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)


def invented(predicted: list[str], text: str) -> list[str]:
    """Returned skills that appear nowhere in the source text (case-insensitive)."""
    low = text.lower()
    return [s for s in predicted if s.lower() not in low]


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


# ---------- Tasks ----------


def cv_cases() -> list[dict]:
    from app.pdf import extract_text
    from scripts.make_sample_cvs import CANDIDATES, write_cv

    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        for c in CANDIDATES:
            path = Path(tmp) / c["file"]
            write_cv(c, path)
            cases.append(
                {
                    "id": c["file"],
                    "text": extract_text(path.read_bytes()),
                    "name": c["name"],
                    "email": c["name"].lower().replace(" ", ".") + "@example.com",
                    "skills": [s.strip() for s in c["skills"].split(",")],
                    "roles": len(c["experience"]),
                }
            )
    return cases


def run_cv(complete) -> dict:
    from app.services.cv_parser import parse_cv

    rows = []
    for case in cv_cases():
        try:
            cv = parse_cv(case["text"], complete)
        except Exception as err:  # a failed item is reported, not fatal
            rows.append({"id": case["id"], "error": type(err).__name__})
            continue
        rows.append(
            {
                "id": case["id"],
                "skill_recall": round(matched_count(cv.skills, case["skills"]) / len(case["skills"]), 3),
                "invented_skills": invented(cv.skills, case["text"]),
                "name_ok": (cv.full_name or "").strip().lower() == case["name"].lower(),
                "email_ok": (cv.email or "").strip().lower() == case["email"],
                "roles_ok": len(cv.experience) == case["roles"],
            }
        )
    ok = [r for r in rows if "error" not in r]
    return {
        "completed": f"{len(ok)}/{len(rows)}",
        "skill_recall": mean([r["skill_recall"] for r in ok]),
        "invented_skills": sum(len(r["invented_skills"]) for r in ok),
        "name_email_accuracy": mean([(r["name_ok"] + r["email_ok"]) / 2 for r in ok]),
        "roles_accuracy": mean([float(r["roles_ok"]) for r in ok]),
        "rows": rows,
    }


def run_job(complete) -> dict:
    from app.services.job_parser import parse_job

    rows = []
    for case in json.loads((HERE / "jobs.json").read_text(encoding="utf-8")):
        exp = case["expected"]
        try:
            job = parse_job(case["text"], complete)
        except Exception as err:
            rows.append({"id": case["id"], "error": type(err).__name__})
            continue
        rows.append(
            {
                "id": case["id"],
                "required_f1": round(f1(job.required_skills, exp["required_skills"]), 3),
                "nice_f1": round(f1(job.nice_to_have_skills, exp["nice_to_have_skills"]), 3),
                "work_model_ok": job.work_model == exp["work_model"],
                "min_years_ok": job.min_years_experience == exp["min_years_experience"],
                "predicted": job.model_dump(include={"required_skills", "nice_to_have_skills", "work_model"}),
            }
        )
    ok = [r for r in rows if "error" not in r]
    return {
        "completed": f"{len(ok)}/{len(rows)}",
        "required_f1": mean([r["required_f1"] for r in ok]),
        "nice_f1": mean([r["nice_f1"] for r in ok]),
        "work_model_accuracy": mean([float(r["work_model_ok"]) for r in ok]),
        "min_years_accuracy": mean([float(r["min_years_ok"]) for r in ok]),
        "rows": rows,
    }


def run_judge_task(complete) -> dict:
    from eval.calibrate import load_pairs, metrics, run_judge

    pairs = load_pairs()
    try:
        predicted, _ = run_judge(pairs, complete)
    except Exception as err:
        return {"completed": "0/1", "error": type(err).__name__}
    m = metrics(pairs, predicted)
    return {"completed": "1/1", "accuracy": m["accuracy"], "false_credit": m["false_credit"], "pairs": len(pairs)}


TASKS = {"cv": run_cv, "job": run_job, "judge": run_judge_task}


# ---------- Report ----------


def fmt(value, pct: bool = False) -> str:
    if value is None:
        return "–"
    return f"{value * 100:.0f}%" if pct else str(value)


def markdown(results: dict) -> str:
    lines = [
        "| Model | CV skill recall | Invented skills | Name + email | Roles | Job required F1 | Job nice F1 "
        "| Work model | Min years | Judge accuracy | False credit | Avg latency | Cost | Failed calls |",
        "|---" * 14 + "|",
    ]
    for model, r in results.items():
        cv, job, jd, u = r.get("cv", {}), r.get("job", {}), r.get("judge", {}), r["usage"]
        cost = "unknown" if u["cost_usd"] is None else f"${u['cost_usd']:.4f}"
        lines.append(
            f"| {model} | {fmt(cv.get('skill_recall'), True)} | {fmt(cv.get('invented_skills'))} "
            f"| {fmt(cv.get('name_email_accuracy'), True)} | {fmt(cv.get('roles_accuracy'), True)} "
            f"| {fmt(job.get('required_f1'))} | {fmt(job.get('nice_f1'))} "
            f"| {fmt(job.get('work_model_accuracy'), True)} | {fmt(job.get('min_years_accuracy'), True)} "
            f"| {fmt(jd.get('accuracy'), True)} | {fmt(jd.get('false_credit'))} "
            f"| {u['avg_latency_ms'] / 1000:.1f} s | {cost} | {u['failed']}/{u['calls']} |"
        )
    return "\n".join(lines)


def main() -> None:
    from app.llm import litellm_completer
    from app.usage import STATS

    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", help="Comma-separated LiteLLM model names")
    parser.add_argument("--tasks", default="cv,job,judge", help="Comma-separated: cv, job, judge")
    args = parser.parse_args()

    default = [os.getenv("LLM_MODEL", "gemini/gemini-4-hydrogen")]
    default += [m.strip() for m in os.getenv("LLM_FALLBACK_MODELS", "").split(",") if m.strip()]
    models = [m.strip() for m in args.models.split(",")] if args.models else list(dict.fromkeys(default))
    tasks = [t.strip() for t in args.tasks.split(",")]

    results = {}
    for model in models:
        print(f"\n=== {model} ===")
        STATS.reset()
        complete = litellm_completer(model, fallbacks=False)
        results[model] = {}
        for task in tasks:
            print(f"  {task} ...", flush=True)
            results[model][task] = TASKS[task](complete)
            print(f"  {task}: { {k: v for k, v in results[model][task].items() if k != 'rows'} }")
        snap = STATS.snapshot().get(model, {"calls": 0, "failed": 0, "avg_latency_ms": 0, "tokens": 0, "cost_usd": 0})
        results[model]["usage"] = {
            **snap,
            "cost_usd": snap["cost_usd"] or None,  # 0 means LiteLLM had no price for this model
        }

    # One file pair per run, so a partial or failed rerun never overwrites earlier results
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    json_path, md_path = out / f"benchmark-{stamp}.json", out / f"benchmark-{stamp}.md"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    table = markdown(results)
    md_path.write_text(f"Benchmark run {stamp}, tasks: {', '.join(tasks)}\n\n{table}\n", encoding="utf-8")
    print("\n" + table)
    print(f"\nSaved {json_path} and {md_path}")


if __name__ == "__main__":
    main()
