# HireLens

AI CV screening and job matching service for English and Arabic CVs.

**Status:** CV parsing is working. In progress: job description analysis, hybrid search with pgvector, a LangGraph agent, and a model benchmark (accuracy, latency, cost).

## What works now

`POST /cv/parse` takes a PDF CV and returns structured JSON (name, contact, skills, experience, education), validated with Pydantic. If the model returns invalid JSON, it is shown the validation error and asked to fix it, up to 2 retries. Any LLM provider works through LiteLLM.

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
tests/                 unit and API tests (LLM is faked)
```
