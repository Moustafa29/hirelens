"""Measure skill matching on labelled pairs: similarity thresholds vs the LLM judge.

Run from the project root:  python -m eval.calibrate
1. Embeds every pair in eval/skill_pairs.csv with EMBEDDING_MODEL and searches for the
   SEMANTIC_STRONG and SEMANTIC_PARTIAL values with the lowest error cost.
2. Asks the LLM judge (LLM_MODEL) to label the same pairs in one call.
Saves both to eval/results/calibration.json. Add --no-judge to skip step 2.

Crediting a skill the candidate does not have is the worst mistake for a screening tool,
so those errors cost more than missing a related skill.
"""

import csv
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from app.embeddings import cosine

HERE = Path(__file__).parent
LABELS = ("strong", "partial", "none")

# COST[true][predicted]
COST = {
    "strong": {"strong": 0, "partial": 1, "none": 2},
    "partial": {"strong": 1, "partial": 0, "none": 1},
    "none": {"strong": 3, "partial": 2, "none": 0},
}


def predict(similarity: float, strong: float, partial: float) -> str:
    if similarity >= strong:
        return "strong"
    return "partial" if similarity >= partial else "none"


def total_cost(rows: list[dict], strong: float, partial: float) -> int:
    return sum(COST[r["label"]][predict(r["similarity"], strong, partial)] for r in rows)


def best_thresholds(rows: list[dict], step: float = 0.01) -> tuple[float, float, int]:
    """Grid search over partial < strong. Ties go to the stricter (higher) thresholds."""
    grid = [round(i * step, 2) for i in range(int(round(1 / step)) + 1)]
    best = None
    for partial in grid:
        for strong in grid:
            if strong <= partial:
                continue
            cost = total_cost(rows, strong, partial)
            key = (cost, -partial, -strong)
            if best is None or key < best[0]:
                best = (key, strong, partial, cost)
    return best[1], best[2], best[3]


def summarise(rows: list[dict], strong: float, partial: float) -> dict:
    return {**metrics(rows, [predict(r["similarity"], strong, partial) for r in rows]), **ranges(rows)}


def metrics(rows: list[dict], predicted: list[str]) -> dict:
    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    for r, guess in zip(rows, predicted, strict=True):
        confusion[r["label"]][guess] += 1
    correct = sum(confusion[t][t] for t in LABELS)
    return {
        "accuracy": round(correct / len(rows), 3),
        "false_credit": confusion["none"]["strong"] + confusion["none"]["partial"],
        "error_cost": sum(COST[r["label"]][g] for r, g in zip(rows, predicted, strict=True)),
        "confusion": confusion,
    }


def ranges(rows: list[dict]) -> dict:
    out = {}
    for label in LABELS:
        sims = [r["similarity"] for r in rows if r["label"] == label]
        out[label] = {"min": min(sims), "mean": round(sum(sims) / len(sims), 3), "max": max(sims)}
    return {"similarity_by_label": out}


def run_judge(pairs: list[dict], complete=None) -> tuple[list[str], str | None]:
    from app.llm import litellm_completer
    from app.schemas import JudgeItem
    from app.services.skill_judge import judge

    items = [JudgeItem(id=i, skill=p["job_skill"], candidates=[p["cv_evidence"]]) for i, p in enumerate(pairs)]
    complete = complete or litellm_completer()
    verdicts = judge(items, complete)
    return [verdicts[i].label for i in range(len(pairs))], getattr(complete, "last_model", None)


def load_pairs(path: Path = HERE / "skill_pairs.csv") -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    from app.embeddings import litellm_embedder

    load_dotenv()
    model = os.getenv("EMBEDDING_MODEL", "gemini/gemini-embedding-001")
    pairs = load_pairs()
    texts = list(dict.fromkeys(t for p in pairs for t in (p["job_skill"], p["cv_evidence"])))
    vectors = dict(zip(texts, litellm_embedder(model)(texts), strict=True))

    rows = [{**p, "similarity": round(cosine(vectors[p["job_skill"]], vectors[p["cv_evidence"]]), 3)} for p in pairs]
    strong, partial, _ = best_thresholds(rows)
    threshold_pred = [predict(r["similarity"], strong, partial) for r in rows]
    report = {
        "embedding_model": model,
        "pairs": len(rows),
        "thresholds": {
            "recommended": {"SEMANTIC_STRONG": strong, "SEMANTIC_PARTIAL": partial},
            **summarise(rows, strong, partial),
        },
    }
    judge_pred = None
    if "--no-judge" not in sys.argv:
        judge_pred, answered_by = run_judge(pairs)
        report["llm_judge"] = {"llm_model": answered_by, **metrics(rows, judge_pred)}
    report["rows"] = [
        {**r, "thresholds": t, **({"judge": judge_pred[i]} if judge_pred else {})}
        for i, (r, t) in enumerate(zip(rows, threshold_pred, strict=True))
    ]

    out = HERE / "results" / "calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'sim':>6}  {'label':8} {'thresh':8} {'judge':8} pair")
    for r in sorted(report["rows"], key=lambda r: -r["similarity"]):
        j = r.get("judge", "-")
        flags = ("T" if r["thresholds"] != r["label"] else " ") + ("J" if j not in ("-", r["label"]) else " ")
        pair = f"{r['job_skill']} | {r['cv_evidence']}"
        print(f"{r['similarity']:>6.3f}  {r['label']:8} {r['thresholds']:8} {j:8} {pair}  {flags}")
    print("\n(T = thresholds wrong, J = judge wrong)")
    print(f"Similarity by label: {report['thresholds']['similarity_by_label']}")
    t = report["thresholds"]

    def line(m: dict) -> str:
        return f"accuracy {m['accuracy']}, false credit {m['false_credit']}, cost {m['error_cost']}"

    print(f"\nThresholds {strong}/{partial}: {line(t)}")
    if judge_pred:
        j = report["llm_judge"]
        print(f"LLM judge ({j['llm_model']}): {line(j)}")
    print("\nFallback thresholds for .env (used only if the judge is down):")
    print(f"SEMANTIC_STRONG={strong}\nSEMANTIC_PARTIAL={partial}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
