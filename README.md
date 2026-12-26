# HireLens

AI CV screening and job matching service for English and Arabic CVs.

**Status:** CV parsing, job post parsing and CV-to-job matching work. In progress: ranking many CVs with pgvector hybrid search, a LangGraph agent, and a model benchmark (accuracy, latency, cost).

## What works now

- `POST /cv/parse` takes a PDF CV and returns structured JSON (contact details, skills, experience, projects, education).
- `POST /jobs/parse` takes a pasted job post and returns required and nice-to-have skills, seniority, minimum years, work model and responsibilities.
- `POST /match` scores a parsed CV against a parsed job from 0 to 100 and explains the fit. `POST /match/upload` does it in one step from a CV PDF and a pasted job post.
- The score is computed in code (70% required skills, 15% nice-to-haves, 15% experience), so it is consistent and testable. Project technologies count as skills. The LLM only writes the summary, strengths and gaps, using the computed facts.
- Skills are matched by meaning, not only by name, with **retrieve then judge**. Embeddings find the 3 CV texts (skills, technologies, highlights) most related to each unmatched skill, then one LLM call labels every skill strong, partial or none, citing only those texts. Strong earns full credit, partial half, and the evidence is returned.
- Why a judge: on 45 labelled skill pairs, embedding similarity could not separate "same skill" from "related skill" (strong pairs averaged 0.692, related pairs 0.674, and Java vs JavaScript scored 0.697). The best similarity thresholds reached 66.7% accuracy. Run `python -m eval.calibrate` to compare thresholds and the judge on the same pairs. The judge's prompt examples are kept out of the eval set, and a test checks it.
- If a provider is down, matching degrades instead of failing: judge, then similarity thresholds, then exact names. The response says which method was used.
- A CV parse that is valid JSON but clearly incomplete (a long CV with no skills) is sent back to the model to fix.
- Skill names are normalised (`pytorch`, `Torch` and `PyTorch` become one skill) so CVs and jobs can be matched.
- Outputs are validated with Pydantic. If the model returns invalid JSON, it sees the validation error and fixes it (up to 2 retries).
- Any LLM provider works through LiteLLM. If a model is busy, the service retries with backoff, falls back to other models, and returns a clear 503 if all are down.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then put your API key in .env
pytest                          # tests run without any API key
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs and try `/cv/parse` with a PDF.

## Layout

```
app/
  main.py              FastAPI app and routes
  schemas.py           Pydantic models
  llm.py               provider-agnostic structured extraction with retry
  pdf.py               PDF text extraction
  services/cv_parser.py  CV parsing prompt and logic
  services/job_parser.py job post parsing prompt and logic
  services/skills.py     skill name normalisation
tests/                 unit and API tests (LLM is faked)
```
