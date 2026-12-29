# HireLens

[![CI](https://github.com/Moustafa29/hirelens/actions/workflows/ci.yml/badge.svg)](https://github.com/Moustafa29/hirelens/actions/workflows/ci.yml)

AI CV screening and job matching service for English and Arabic CVs.

**Status:** CV parsing, job parsing, matching, ranking, the screening agent and the web page work. Next: benchmark results, deployment and a demo video.

## What works now

- `POST /cv/parse` takes a PDF CV and returns structured JSON (contact details, skills, experience, projects, education).
- `POST /jobs/parse` takes a pasted job post and returns required and nice-to-have skills, seniority, minimum years, work model and responsibilities.
- `POST /match` scores a parsed CV against a parsed job from 0 to 100 and explains the fit. `POST /match/upload` does it in one step from a CV PDF and a pasted job post.
- The score is computed in code (70% required skills, 15% nice-to-haves, 15% experience), so it is consistent and testable. Project technologies count as skills. The LLM only writes the summary, strengths and gaps, using the computed facts.
- Skills are matched by meaning, not only by name, with **retrieve then judge**. Embeddings find the 3 CV texts (skills, technologies, highlights) most related to each unmatched skill, then one LLM call labels every skill strong, partial or none, citing only those texts. Strong earns full credit, partial half, and the evidence is returned.
- Why a judge: on 45 labelled skill pairs, embedding similarity could not separate "same skill" from "related skill" (strong pairs averaged 0.692, related pairs 0.674, and Java vs JavaScript scored 0.697). The best similarity thresholds reached 66.7% accuracy. Run `python -m eval.calibrate` to compare thresholds and the judge on the same pairs. The judge's prompt examples are kept out of the eval set, and a test checks it.
- If a provider is down, matching degrades instead of failing: judge, then similarity thresholds, then exact names. The response says which method was used.
- `POST /candidates` stores a parsed CV in PostgreSQL with its embedding (pgvector). The PDF's SHA-256 hash is stored too, so uploading the same CV again costs no LLM calls.
- `POST /jobs/rank` ranks stored candidates for a job post in two stages:
  1. **Hybrid retrieval** over every candidate: pgvector cosine search (HNSW index) plus PostgreSQL full-text search for the job's skills, fused with reciprocal rank fusion (RRF). Semantic search finds related experience, keyword search finds exact tools, and RRF needs no score tuning.
  2. **Rerank** the top candidates with the full skill matcher. The LLM judge sees all of them in **one batched call**, so a ranking costs 2 LLM calls (job parse + judge) instead of 1 + one per candidate.
  Each result shows its retrieval rank, which retrievers found it, and matched, partial and missing skills.
- `POST /agent/screen` runs a **LangGraph screening agent**. Unlike the fixed ranking pipeline, it decides what to do: it searches candidates, widens the search if too few are strong, opens the profiles of strong and borderline candidates to check the evidence, skips clear rejects, then writes a shortlist with a verdict, gaps and tailored interview questions for each candidate. Guardrails: three read-only tools, a step limit, the full tool trace in the response, the report may only include candidates the agent actually looked at, and scores always come from the computed match, never from the model. If the model fails after the agent has gathered data, the response still returns a shortlist built from the computed scores (`report_source: "computed"`), so the expensive work is not thrown away.
- The job parser marks up to 3 **core skills** (named in the title or stressed as "strong" or "hands-on"). They count double in the score, and missing core skills are listed first.
- **Usage tracking:** every LLM and embedding call records tokens, latency and cost. Each response carries `X-LLM-Calls`, `X-LLM-Tokens`, `X-LLM-Cost-USD` and `X-Process-Time-Ms` headers, and `GET /stats` shows totals per model since startup, including failed calls.
- **Web page** at `/`: add CVs, paste a job post, rank candidates or run the agent. Each candidate's skills are marked against the job like a highlighter on paper: highlighted if the CV shows the skill, half highlighted for related experience, plain if missing. All CV and model text is escaped before display.
- **API key:** set `API_KEY` and every endpoint that reads candidate data, changes data or calls an LLM needs an `X-API-Key` header (compared in constant time). `/health` and the page stay open.
- **Benchmark:** `python -m eval.benchmark --models a,b` runs each model alone on CV parsing (6 sample CVs, labels from the generator), job parsing (4 labelled posts, one in Arabic) and the skill judge (45 pairs), and reports accuracy, invented skills, latency and cost.
- A CV parse that is valid JSON but clearly incomplete (a long CV with no skills) is sent back to the model to fix.
- Skill names are normalised (`pytorch`, `Torch` and `PyTorch` become one skill) so CVs and jobs can be matched.
- Outputs are validated with Pydantic. If the model returns invalid JSON, it sees the validation error and fixes it (up to 2 retries).
- Any LLM provider works through LiteLLM. If a model is busy, the service retries with backoff, falls back to other models, and returns a clear 503 if all are down.

## Run it

Start PostgreSQL with pgvector (needs Docker):

```bash
docker compose up -d
```

Then the app:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env          # then put your API key in .env
pytest                          # tests run without any API key
ruff check . && ruff format --check .
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the web page, or http://127.0.0.1:8000/docs for the API.

To try ranking with fictional sample CVs, keep the server running and in another terminal:

```bash
python -m scripts.make_sample_cvs           # writes 6 sample CVs to eval/sample_cvs/
python -m scripts.load_cvs eval/sample_cvs  # uploads them to /candidates
```

Then paste a job post into `/jobs/rank`.

To run the API in Docker too (on port 8080):

```bash
docker compose --profile app up -d --build
```

CI (GitHub Actions) runs lint, all tests against a real PostgreSQL with pgvector, and a Docker build on every push. Database tests run when `TEST_DATABASE_URL` is set (see `.env.example`).

## Deploy (free tiers, no card needed)

The live demo runs on a Hugging Face Space (Docker, free CPU) with Neon as the database (PostgreSQL with pgvector).

1. **Neon:** create a free project (region: Frankfurt) and copy the direct connection string (ending in `?sslmode=require`). The app creates the `vector` extension and tables on first use.
2. **Hugging Face:** create a Space with the Docker SDK (blank template, free CPU), then upload the two files from `deploy/huggingface/`. The Space image clones this GitHub repo at build time.
3. In the Space's **Settings > Variables and secrets**, add the secrets `GEMINI_API_KEY`, `DATABASE_URL` and `API_KEY` (a long random string), and the variables `LLM_MODEL`, `LLM_FALLBACK_MODELS`, `EMBEDDING_MODEL` and `EMBEDDING_DIM` (see `.env.example`).
4. Open the Space, enter the API key at the top right, and add CVs, or load the samples:
   `python -m scripts.load_cvs eval/sample_cvs --api https://<user>-hirelens.hf.space --key <API_KEY>`

To deploy a new version, push to GitHub, then use **Factory rebuild** in the Space settings. Free-tier behaviour: the Space sleeps after 48 hours without visits, and Neon's free compute pauses after 5 minutes idle and resumes on the next query.

## Layout

```
app/
  main.py                  FastAPI app and routes
  schemas.py               Pydantic models
  llm.py                   provider-agnostic structured extraction, retries and fallback models
  embeddings.py            embeddings through LiteLLM, with a cache
  db.py                    PostgreSQL + pgvector candidate store, vector and full-text search
  pdf.py                   PDF text extraction
  services/cv_parser.py    CV parsing prompt and completeness check
  services/job_parser.py   job post parsing prompt
  services/skills.py       skill name normalisation
  services/matcher.py      CV-to-job scoring: exact, retrieve, judge
  services/skill_judge.py  LLM judge for skill matches
  services/ranker.py       hybrid retrieval with RRF, then rerank
  services/agent.py        LangGraph screening agent with tools, trace and guardrails
  usage.py                 tokens, cost and latency per call, per request and per model
  security.py              API key check
  static/index.html        the web page (no build step)
eval/                      labelled skill pairs and jobs, calibration and model benchmark
scripts/                   sample CV generator and bulk loader
tests/                     unit, API and database tests (LLM and embeddings are faked)
docker-compose.yml         PostgreSQL 16 with pgvector, and the API (profile "app")
Dockerfile                 API image (non-root, health check, honours PORT)
deploy/huggingface/        Hugging Face Space files (README header and Dockerfile)
.github/workflows/ci.yml   lint, tests with PostgreSQL, Docker build
```
