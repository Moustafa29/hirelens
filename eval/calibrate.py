"""Pick the semantic-matching thresholds from labelled data instead of guessing.

Run from the project root:  python -m eval.calibrate
It embeds every pair in eval/skill_pairs.csv with EMBEDDING_MODEL, then searches for the
SEMANTIC_STRONG and SEMANTIC_PARTIAL values with the lowest error cost, and saves the
results to eval/results/calibration.json.

Crediting a skill the candidate does not have is the worst mistake for a screening tool,
so those errors cost more than missing a related skill.
"""

import csv
import json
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
    confusion = {t: {p: 0 for p in LABELS} for t in LABELS}
    for r in rows:
        confusion[r["label"]][predict(r["similarity"], strong, partial)] += 1
    ranges = {}
    for label in LABELS:
        sims = [r["similarity"] for r in rows if r["label"] == label]
        ranges[label] = {"min": min(sims), "mean": round(sum(sims) / len(sims), 3), "max": max(sims)}
    correct = sum(confusion[t][t] for t in LABELS)
    return {
        "accuracy": round(correct / len(rows), 3),
        "confusion": confusion,
        "similarity_by_label": ranges,
    }


def load_pairs(path: Path = HERE / "skill_pairs.csv") -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    import os

    from app.embeddings import litellm_embedder

    load_dotenv()
    model = os.getenv("EMBEDDING_MODEL", "gemini/gemini-embedding-001")
    pairs = load_pairs()
    texts = list(dict.fromkeys(t for p in pairs for t in (p["job_skill"], p["cv_evidence"])))
    vectors = dict(zip(texts, litellm_embedder(model)(texts)))

    rows = [
        {**p, "similarity": round(cosine(vectors[p["job_skill"]], vectors[p["cv_evidence"]]), 3)}
        for p in pairs
    ]
    strong, partial, cost = best_thresholds(rows)
    report = {
        "embedding_model": model,
        "pairs": len(rows),
        "recommended": {"SEMANTIC_STRONG": strong, "SEMANTIC_PARTIAL": partial},
        "error_cost": cost,
        **summarise(rows, strong, partial),
        "rows": sorted(rows, key=lambda r: -r["similarity"]),
    }
    out = HERE / "results" / "calibration.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'similarity':>10}  {'label':8} {'predicted':9}  pair")
    for r in report["rows"]:
        guess = predict(r["similarity"], strong, partial)
        flag = "" if guess == r["label"] else "  <-- wrong"
        print(f"{r['similarity']:>10.3f}  {r['label']:8} {guess:9}  {r['job_skill']} | {r['cv_evidence']}{flag}")
    print(f"\nSimilarity by label: {report['similarity_by_label']}")
    print(f"Accuracy: {report['accuracy']}  (error cost {cost})")
    print("\nPut these in .env:")
    print(f"SEMANTIC_STRONG={strong}\nSEMANTIC_PARTIAL={partial}")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
