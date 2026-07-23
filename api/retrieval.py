"""
Hybrid retrieval over the SoHo co-op index.

- Semantic side: vector search over `chunks` (pgvector, cosine).
- Structured side: optional SQL filters on `buildings` (year, class, units, district).

Returned rows carry building metadata so the generator (M4) can cite source +
building. Run directly for a smoke test:  python api/retrieval.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

_oc: OpenAI | None = None


def _openai() -> OpenAI:
    global _oc
    if _oc is None:
        _oc = OpenAI(api_key=config.require("OPENAI_API_KEY"))
    return _oc


_BUILDINGS_CACHE: list[tuple[str, str]] | None = None  # (bbl, address)


def _buildings() -> list[tuple[str, str]]:
    global _BUILDINGS_CACHE
    if _BUILDINGS_CACHE is None:
        with psycopg.connect(config.DATABASE_URL) as conn, conn.cursor() as cur:
            cur.execute("SELECT bbl, address FROM buildings")
            _BUILDINGS_CACHE = cur.fetchall()
    return _BUILDINGS_CACHE


def building_filter(question: str) -> str | None:
    """If the question names a specific building (e.g. "100 Greene Street"), return a
    SQL predicate pinning retrieval to that building so vector search can't drift to
    adjacent co-ops. Matches "<number> <first street word>" against known addresses."""
    q = question.upper()
    hits = set()
    for bbl, addr in _buildings():
        parts = addr.split()
        if len(parts) < 2:
            continue
        token = f"{parts[0]} {parts[1]}"  # e.g. "100 GREENE"
        if token in q:
            hits.add(bbl)
    if not hits:
        return None
    ids = ", ".join(f"'{b}'" for b in hits)
    return f"b.bbl IN ({ids})"


def embed_query(q: str) -> np.ndarray:
    return np.array(_openai().embeddings.create(model=config.EMBED_MODEL, input=q).data[0].embedding,
                    dtype=np.float32)


def search(query: str, k: int = 6, filters: str | None = None) -> list[dict]:
    """filters: optional SQL predicate over `buildings` (e.g. "yearbuilt < 1870
    AND bldgclass IN ('C8','D0')"). Vector-ranks the matching buildings' chunks."""
    vec = embed_query(query)
    where = f"WHERE {filters}" if filters else ""
    sql = f"""
        SELECT c.bbl, c.doc_type, c.content,
               b.address, b.yearbuilt, b.bldgclass, b.ownername,
               1 - (c.embedding <=> %s) AS score
        FROM chunks c
        JOIN buildings b ON b.bbl = c.bbl
        {where}
        ORDER BY c.embedding <=> %s
        LIMIT %s
    """
    with psycopg.connect(config.DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(sql, (vec, vec, k))
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


_STOP = {"the", "a", "an", "of", "and", "is", "are", "was", "were", "what", "who",
         "which", "to", "in", "on", "for", "it", "its", "do", "does", "me", "show",
         "have", "has", "had", "with", "that", "this", "at", "by", "or", "be", "as",
         "co", "op", "coop", "building", "buildings", "street", "list", "give"}


def keyword_search(query: str, k: int = 6) -> list[dict]:
    """Control-group baseline: lexical full-text search over chunk content (Postgres
    FTS, ts_rank), OR-matching content terms instead of vector similarity. Fair BM25-
    style baseline — it still can't match meaning ('ornate facade' won't find 'vault
    lights'), which is where embeddings win."""
    tokens = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOP and len(t) > 1]
    if not tokens:
        return []
    tsquery = " | ".join(tokens)
    sql = """
        SELECT c.bbl, c.doc_type, c.content,
               b.address, b.yearbuilt, b.bldgclass, b.ownername,
               ts_rank(to_tsvector('english', c.content), to_tsquery('english', %s)) AS score
        FROM chunks c
        JOIN buildings b ON b.bbl = c.bbl
        WHERE to_tsvector('english', c.content) @@ to_tsquery('english', %s)
        ORDER BY score DESC
        LIMIT %s
    """
    with psycopg.connect(config.DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(sql, (tsquery, tsquery, k))
        cols = [d.name for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def _demo(query: str, **kw):
    print(f"\n### Q: {query}" + (f"   [filter: {kw['filters']}]" if kw.get("filters") else ""))
    for r in search(query, **kw):
        print(f"  [{r['score']:.3f}] {r['address']:<22} ({r['doc_type']}) "
              f"{int(r['yearbuilt']) if r['yearbuilt'] else '—'}")
        print(f"          {r['content'][:140]}...")


if __name__ == "__main__":
    _demo("ornate cast-iron facade designed by Henry Fernbach")
    _demo("buildings with a history of heating and water leak complaints")
    _demo("which co-ops have had the most landmark-approved restoration work")
    _demo("oldest pre-1870 cast-iron architecture", k=4,
          filters="yearbuilt < 1870 AND bldgclass IN ('C8','D0')")
