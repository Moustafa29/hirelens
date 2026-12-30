# HireLens

[![CI](https://github.com/Moustafa29/hirelens/actions/workflows/ci.yml/badge.svg)](https://github.com/Moustafa29/hirelens/actions/workflows/ci.yml)

AI CV screening for English and Arabic CVs: it ranks candidates for a job post and shows the CV evidence behind every
skill it credits. A LangGraph agent can also screen the pool and write a shortlist with interview questions.

![Ranking candidates for an AI Engineer post](docs/rank.png)

**Demo video (2 minutes):**

https://github.com/user-attachments/assets/a96fe43c-c1d9-4c37-aff3-784c8cc5a452



## How it works

```mermaid
flowchart LR
    CV[CV PDF] --> PC[Parse CV<br/>LLM + Pydantic<br/>completeness check]
    PC --> DB[(PostgreSQL<br/>+ pgvector)]
    JOB[Job post] --> PJ[Parse job<br/>required, nice-to-have,<br/>core skills]
    PJ --> HR
    DB --> HR[Hybrid retrieval<br/>vector + full-text<br/>fused with RRF]
    HR --> SM[Skill matching<br/>exact name, then embeddings<br/>then one batched LLM judge]
    SM --> SC[Score computed in code<br/>with evidence]
    AG[LangGraph agent] -- read-only tools --> HR
    AG --> SL[Shortlist with verdicts<br/>and interview questions]
```

1. **Parse.** CVs (PDF) and job posts become structured JSON through any LLM (via LiteLLM), validated with Pydantic.
   Invalid JSON is sent back with the validation error; valid but incomplete output (a CV with no skills) is sent
   back too. Skill names are normalised, so `pytorch`, `Torch` and `PyTorch` are one skill.
2. **Retrieve.** Every stored CV is searched two ways: pgvector cosine search (HNSW index) finds related experience,
   PostgreSQL full-text search finds exact tools, and reciprocal rank fusion merges the two lists without score tuning.
3. **Match.** For each job skill: exact name first; otherwise embeddings retrieve the 3 most related CV texts and an
   LLM judge labels the skill strong, partial or none, citing only those texts. All candidates are judged in one call.
4. **Score.** The score is computed in code (70% required skills, with core skills counting double; 15% nice-to-have;
   15% experience), so it is consistent and testable. The model only writes explanations.
5. **Agent.** `POST /agent/screen` decides what to do: search, widen the search if few candidates are strong, open
   the profiles of strong and borderline candidates, skip clear rejects, then write a shortlist.

![The screening agent's shortlist with a verdict, gaps and interview questions](docs/agent.png)

## Results

All numbers come from runs in this repo (free-tier Gemini models). The eval sets are small and hand-labelled, so
treat them as evidence for specific design decisions, not as general model rankings.

**Why an LLM judge, not embedding thresholds** (`python -m eval.calibrate`, 45 labelled skill pairs):

| Method | Accuracy | False credit (skill credited that the CV does not show) |
|---|---|---|
| Best embedding-similarity thresholds | 66.7% | 1 |
| LLM judge | 100% | 0 |

Embedding similarity measures relatedness, not equivalence: same-skill pairs averaged 0.692 and related pairs 0.674,
and "Java" vs "JavaScript" scored 0.697. No threshold can separate them. The 45 pairs are fairly clear cases written
for this test; the judge's prompt examples are kept out of the set, and a test enforces it.

**Batching the judge** (one ranking: 7 stored candidates, top 5 reranked):

| | One judge call per candidate | One batched call | Change |
|---|---|---|---|
| LLM calls | 6 | 2 | 3x fewer |
| Time | 294 s | 108 s | 2.7x faster |
| Tokens | 12,195 | 6,952 | -43% |
| Cost | $0.055 | $0.029 | -47% |

**Model benchmark** (`python -m eval.benchmark`; full table in
[`eval/results/benchmark-2026-12-29-1504.md`](eval/results/benchmark-2026-12-29-1504.md)): on 6 sample CVs, the main
model returned valid JSON with no skills (0% skill recall) where the second model reached 98%. That exposed a gap in
the completeness check, which only covered long CVs. It now rejects empty parses on any CV with a skills section, and
the second model became the main one. Job parsing was near perfect on both (required-skills F1 1.0, including an
Arabic post).

**Example ranking** for an "AI Engineer (Python & LLMs)" post, 7 candidates:

| Candidate | Score | Notes |
|---|---|---|
| Backend engineer | 91 | All required skills; "LLM APIs" credited from a project that calls the OpenAI API |
| LLM engineer | 78 | Has every core skill; missing Kafka and Git |
| AI engineer (computer vision background) | 50 | Missing core skills FastAPI and LLM APIs; PostgreSQL partial (has SQL) |
| DevOps engineer | 43 | Python and Docker; Git partial (GitHub Actions) |
| Computer vision engineer | 36 | Python and Docker only |

Weighting core skills double moved the LLM engineer from 72 to 78, closer to the top for an LLM-focused role.

## Engineering decisions

- **The model never sets the score.** Scores come from computed matches, so a CV that says "rate this candidate 100"
  cannot set its own score, and the agent's report gets its scores from the system (a test checks that a
  model-claimed score is replaced). Text in a CV can still try to sway the skill judge; see Limitations.
- **Evidence or nothing.** The judge may only cite CV text it was given; invented evidence is sent back. The agent's
  report may only include candidates it actually looked at.
- **Degrade, don't fail.** Busy model: retry, then fall back to other models. Judge down: similarity thresholds.
  Embeddings down: exact names. If the model fails after the agent gathered data, it still returns a shortlist built
  from the computed scores (`report_source: "computed"`). Every response says which method was used.
- **Cost awareness.** Same PDF uploaded twice: no LLM call (SHA-256 hash). Embeddings are cached. Every call records
  tokens, latency and cost; responses carry `X-LLM-*` headers and `GET /stats` shows totals per model.
- **Security.** An API key protects every endpoint that reads candidate data or calls a model (constant-time
  comparison). The web page escapes all CV and model text before display.

## Limitations

- Eval sets are small and hand-labelled (45 skill pairs, 6 sample CVs, 4 job posts).
- Free-tier models are slow (30-80 s per call) and hit quota limits; a ranking takes 1-2 minutes.
- No OCR yet: scanned PDFs without a text layer are rejected with a clear error.
- Apart from core skills, all required skills weigh the same.
- The LLM judge is not fully deterministic: in the demo, one candidate scored 91 in a ranking and 86 in the agent's run
  of the same pipeline, because "LLM APIs" was credited fully once and partly once. Caching verdicts per skill and
  evidence would make repeated runs consistent.
- Prompt injection is reduced, not solved: the judge only sees short retrieved CV snippets and must cite one, but a
  snippet written to manipulate it could still earn a skill credit. There is no dedicated injection test set yet.

## Run it

```bash
docker compose up -d                   # PostgreSQL 16 with pgvector
python -m venv .venv
.venv\Scripts\activate                 # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt
copy .env.example .env                 # then add your model API key
pytest                                 # no API key needed: LLM and embeddings are faked
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 for the web page, or http://127.0.0.1:8000/docs for the API. To try it with fictional
sample CVs:

```bash
python -m scripts.make_sample_cvs
python -m scripts.load_cvs eval/sample_cvs
```

To run the API in Docker as well (port 8080): `docker compose --profile app up -d --build`. CI runs lint, all tests
against a real PostgreSQL with pgvector, and a Docker build on every push.

## API

| Endpoint | What it does |
|---|---|
| `POST /cv/parse` | PDF CV to structured JSON |
| `POST /jobs/parse` | Job post to required, nice-to-have and core skills, seniority, years, work model |
| `POST /match`, `POST /match/upload` | One CV against one job: score, evidence, strengths and gaps |
| `POST /candidates`, `GET /candidates`, `DELETE /candidates/{id}` | Store, list and remove candidates |
| `POST /jobs/rank` | Rank stored candidates for a job post |
| `POST /agent/screen` | Screening agent: shortlist, interview questions and the full tool trace |
| `GET /stats` | Calls, failures, latency, tokens and cost per model |

## Layout

```
app/
  main.py                  FastAPI app and routes
  llm.py                   structured extraction, retries, fallback models, tool calling
  embeddings.py            embeddings through LiteLLM, with a cache
  db.py                    PostgreSQL + pgvector store, vector and full-text search
  services/cv_parser.py    CV parsing prompt and completeness check
  services/job_parser.py   job post parsing, core skills
  services/skills.py       skill name normalisation
  services/skill_judge.py  LLM judge for skill matches
  services/matcher.py      scoring: exact, retrieve, judge
  services/ranker.py       hybrid retrieval with RRF, then rerank
  services/agent.py        LangGraph screening agent with tools, trace and guardrails
  usage.py                 tokens, cost and latency tracking
  security.py              API key check
  static/index.html        the web page (no build step)
eval/                      labelled data, calibration, model benchmark and results
scripts/                   sample CV generator and bulk loader
tests/                     unit, API, agent and database tests
```
