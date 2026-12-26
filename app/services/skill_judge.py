"""LLM judge for skill matches.

Embeddings retrieve the most related CV evidence for each job skill, but they measure relatedness,
not equivalence (Java and JavaScript score as close as LLM APIs and OpenAI API). The judge makes the
final call in one batched request, and may only cite evidence it was given.
The prompt's examples are deliberately not in eval/skill_pairs.csv, so the eval is not leaked.
"""

import json

from app.llm import Completer, extract_structured
from app.schemas import JudgeItem, SkillJudgement, SkillJudgements

JUDGE_PROMPT = """You decide whether a candidate has each skill a job asks for.
Each item has an id, a job skill, and candidate texts taken from the CV. Label each item:
- strong: a candidate text shows the same skill, or a direct equivalent or a specific instance of it
  (e.g. "Terraform" for "infrastructure as code", "Celery" for "task queues").
- partial: closely related and quickly transferable, but not the same
  (e.g. "Vue" for "Angular", "Memcached" for "Redis").
- none: different skills, even if the names or fields look similar (e.g. "C" for "C#").
Rules:
- Judge only from the candidate texts given. Never assume other experience.
- evidence: copy the one candidate text that supports the label exactly; null when the label is none.
- Return exactly one judgement per id.
Return JSON that matches the provided schema."""


def judge(items: list[JudgeItem], complete: Completer) -> dict[int, SkillJudgement]:
    if not items:
        return {}
    by_id = {item.id: item for item in items}

    def check(result: SkillJudgements) -> str | None:
        ids = [j.id for j in result.judgements]
        if sorted(ids) != sorted(by_id):
            return f"Return exactly one judgement for each id {sorted(by_id)}; you returned ids {ids}."
        for j in result.judgements:
            if j.label != "none" and j.evidence not in by_id[j.id].candidates:
                return f"Item {j.id}: evidence must be copied exactly from its candidates."
        return None

    payload = json.dumps([item.model_dump() for item in items], ensure_ascii=False)
    result = extract_structured(payload, SkillJudgements, JUDGE_PROMPT, complete, check=check)
    return {j.id: j for j in result.judgements}
