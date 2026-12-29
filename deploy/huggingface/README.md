---
title: HireLens
emoji: 🔎
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: AI CV screening with the evidence for every match
---

# HireLens

Screen CVs against a job post: hybrid search (pgvector + full text), an LLM skill judge that cites the CV evidence,
and a LangGraph screening agent that writes a shortlist with interview questions.

Code, tests and benchmark results: https://github.com/Moustafa29/hirelens

The API is protected with an API key, so the live demo can't be used to spend the model quota.
