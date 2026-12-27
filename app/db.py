"""PostgreSQL storage for candidates, with pgvector for semantic search and full-text search for keywords.

Set DATABASE_URL, e.g. postgresql://hirelens:hirelens@localhost:5433/hirelens (see docker-compose.yml).
"""

import json
import os
from dataclasses import dataclass
from datetime import datetime

import psycopg

from app.schemas import CVProfile


def vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"


@dataclass
class CandidateRow:
    id: int
    full_name: str | None
    email: str | None
    skills: int
    created_at: datetime


class CandidateStore:
    def __init__(self, url: str, dim: int):
        self.url = url
        self.dim = int(dim)

    def connect(self) -> psycopg.Connection:
        return psycopg.connect(self.url, autocommit=True)

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS candidates (
                    id SERIAL PRIMARY KEY,
                    cv_hash TEXT UNIQUE NOT NULL,
                    full_name TEXT,
                    email TEXT,
                    profile JSONB NOT NULL,
                    search_text TEXT NOT NULL,
                    search_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', search_text)) STORED,
                    embedding vector({self.dim}) NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            # HNSW for fast approximate cosine search, GIN for full-text search
            conn.execute(
                "CREATE INDEX IF NOT EXISTS candidates_embedding_idx "
                "ON candidates USING hnsw (embedding vector_cosine_ops)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS candidates_search_idx ON candidates USING gin (search_tsv)")

    def find_by_hash(self, cv_hash: str) -> int | None:
        with self.connect() as conn:
            row = conn.execute("SELECT id FROM candidates WHERE cv_hash = %s", (cv_hash,)).fetchone()
        return row[0] if row else None

    def add(self, cv_hash: str, profile: CVProfile, search_text: str, embedding: list[float]) -> int:
        with self.connect() as conn:
            row = conn.execute(
                """
                INSERT INTO candidates (cv_hash, full_name, email, profile, search_text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (cv_hash) DO UPDATE SET cv_hash = EXCLUDED.cv_hash
                RETURNING id
                """,
                (
                    cv_hash,
                    profile.full_name,
                    profile.email,
                    json.dumps(profile.model_dump(), ensure_ascii=False),
                    search_text,
                    vector_literal(embedding),
                ),
            ).fetchone()
        return row[0]

    def get(self, candidate_id: int) -> CVProfile | None:
        with self.connect() as conn:
            row = conn.execute("SELECT profile FROM candidates WHERE id = %s", (candidate_id,)).fetchone()
        return CVProfile.model_validate(row[0]) if row else None

    def all(self) -> list[CandidateRow]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id, full_name, email, jsonb_array_length(profile->'skills'), created_at
                FROM candidates ORDER BY id
                """
            ).fetchall()
        return [CandidateRow(*r) for r in rows]

    def delete(self, candidate_id: int) -> bool:
        with self.connect() as conn:
            return conn.execute("DELETE FROM candidates WHERE id = %s", (candidate_id,)).rowcount > 0

    def vector_search(self, query: list[float], limit: int) -> list[int]:
        """Candidate ids by cosine distance to the query vector, closest first."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id FROM candidates ORDER BY embedding <=> %s::vector LIMIT %s",
                (vector_literal(query), limit),
            ).fetchall()
        return [r[0] for r in rows]

    def text_search(self, query: str, limit: int) -> list[int]:
        """Candidate ids by full-text rank. `query` uses web search syntax: "exact phrase" OR word."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT id FROM candidates, websearch_to_tsquery('simple', %s) q
                WHERE search_tsv @@ q
                ORDER BY ts_rank_cd(search_tsv, q) DESC, id
                LIMIT %s
                """,
                (query, limit),
            ).fetchall()
        return [r[0] for r in rows]


def store_from_env() -> CandidateStore | None:
    from app.embeddings import embedding_dim

    url = os.getenv("DATABASE_URL")
    if not url:
        return None
    store = CandidateStore(url, embedding_dim())
    store.init_schema()
    return store
