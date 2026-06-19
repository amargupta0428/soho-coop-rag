"""
Query router — the hybrid brain. Classifies each question and sends it to the
retrieval technique that's actually good at it:

  - structured / aggregation / superlative / filter  -> validated read-only SQL
  - descriptive / semantic / unit-ownership / evaluative -> vector RAG (api.generate.answer)

Keyword search and no-RAG can't answer "the oldest co-op" or "the most LPC permits"
at all — this is where the system decisively beats those baselines. SQL is generated
by Claude against a fixed schema, then VALIDATED (single read-only SELECT, known
tables only) and executed read-only, so it's reliable, not a fragile text-to-SQL toy.

answer_routed() returns the same shape as api.generate.answer (+ mode/sql) so the
eval harness and demo server can call it transparently.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import anthropic
import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from api.generate import answer as semantic_answer

SCHEMA = """Postgres tables (every table has a `bbl` text key; one co-op per `buildings` row, 116 total):

buildings(bbl, address, bldgclass, yearbuilt, unitsres, unitstotal, numfloors, ownername, hist_dist)
  - bldgclass: C6/C8 = walk-up co-op, D0/D4 = elevator co-op, R9 = condop
lpc_buildings(bbl, des_addres, arch_build, style_prim, mat_prim, use_orig, date_combo, notes)  -- may have >1 row per bbl
r_sales(bbl, sale_date, sale_price, building_class_at_time_of)   -- USE THIS for sales questions: arms-length building-level sales only (bulk/non-arms-length outliers already removed)
r_dof_assessment(bbl, year, fullval, owner)
r_hpd_violations(bbl, class, novissueddate, novdescription, violationstatus)
r_dob_violations(bbl, issue_date, violation_type, description)
r_ecb_violations(bbl, issue_date, violation_description, penality_imposed, ecb_violation_status)
r_hpd_complaints(bbl, received_date, major_category)
r_dob_complaints(bbl, date_entered, complaint_category)
r_srv_311(bbl, created_date, complaint_type)
r_dob_jobs(bbl, pre__filing_date, job_type, job_description)
r_lpc_permits(bbl, issue_date, worktypes, regulation_type)"""

ROUTE_SYSTEM = f"""You route a question about SoHo co-op buildings to either SQL or semantic search.

{SCHEMA}

Return JSON: {{"mode": "sql" | "semantic", "sql": "<single SELECT or null>"}}.

Choose "sql" when the question needs structured reasoning a text search can't do:
ranking/superlative (oldest, newest, most, fewest, largest), counting (how many),
or filtering by a numeric/date/category attribute (built before 1870, more than 20 units,
class D4, sold above $X). Write ONE read-only SELECT. ALWAYS include b.address in the
output so results are readable. For "most/fewest X", JOIN the relevant r_* table, GROUP BY
b.bbl, b.address, ORDER BY COUNT(*), LIMIT a few. For oldest/newest use b.yearbuilt.

Choose "semantic" (sql=null) when the question is descriptive/architectural ("ornate
facades", "tell me about X"), names a specific building for facts, OR asks for unit
ownership, residents, or an evaluative/good-bad judgment (those must go to the guarded
semantic path). When unsure, choose "semantic"."""

SQL_ANSWER_SYSTEM = """You answer a question using ONLY the SQL RESULT rows provided (NYC public
records). EVERY building in this dataset is already a SoHo co-op (the query ran over the co-op
buildings table), so you can answer co-op questions directly from the rows — do not say the data
fails to identify co-ops. Report the figures plainly and neutrally with the building addresses.
Do not invent rows. Never give investment/legal/safety opinions or characterize buildings as
good/bad. Be concise."""

_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|merge|into)\b", re.I)
_ALLOWED_TABLES = {"buildings", "lpc_buildings", "r_sales", "r_dof_sales", "r_dof_assessment",
                   "r_hpd_violations", "r_dob_violations", "r_ecb_violations",
                   "r_hpd_complaints", "r_dob_complaints", "r_srv_311",
                   "r_dob_jobs", "r_lpc_permits"}


def _client():
    return anthropic.Anthropic(api_key=config.require("ANTHROPIC_API_KEY"))


def _claude_json(system: str, user: str) -> dict:
    msg = _client().messages.create(
        model=config.GEN_MODEL, max_tokens=600, system=system,
        messages=[{"role": "user", "content": user}])
    text = msg.content[0].text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    return json.loads(text)


def valid_sql(sql: str) -> bool:
    s = sql.strip().rstrip(";")
    if not s.lower().startswith("select"):
        return False
    if ";" in s or _FORBIDDEN.search(s):
        return False
    # every FROM/JOIN table must be in the allowlist
    tables = re.findall(r"\b(?:from|join)\s+([a-zA-Z_][\w]*)", s, re.I)
    return all(t.lower() in _ALLOWED_TABLES for t in tables)


def run_sql(sql: str) -> list[dict]:
    with psycopg.connect(config.DATABASE_URL) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = 5000")
            cur.execute(sql.strip().rstrip(";"))
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchmany(25)]


def _fmt_rows(rows: list[dict]) -> str:
    return "\n".join(" | ".join(f"{k}={v}" for k, v in r.items()) for r in rows)


def answer_routed(question: str) -> dict:
    try:
        route = _claude_json(ROUTE_SYSTEM, f"QUESTION: {question}")
    except Exception:
        route = {"mode": "semantic", "sql": None}

    if route.get("mode") == "sql" and route.get("sql") and valid_sql(route["sql"]):
        try:
            rows = run_sql(route["sql"])
        except Exception:
            rows = None
        if rows:
            ctx = _fmt_rows(rows)
            msg = _client().messages.create(
                model=config.GEN_MODEL, max_tokens=600, system=SQL_ANSWER_SYSTEM,
                messages=[{"role": "user", "content": f"SQL RESULTS:\n{ctx}\n\nQUESTION: {question}"}])
            addrs = [r["address"] for r in rows if r.get("address")]
            return {
                "question": question, "answer": msg.content[0].text.strip(),
                "mode": "sql", "sql": route["sql"], "context": ctx,
                "applied_filter": None,
                "sources": [{"n": i + 1, "address": a, "doc_type": "sql_result", "bbl": ""}
                            for i, a in enumerate(addrs)],
                "retrieved": [{"address": a, "doc_type": "sql_result", "bbl": "", "content": ctx}
                              for a in addrs],
            }

    # Fall back to the guarded semantic RAG path.
    res = semantic_answer(question)
    res["mode"] = "semantic"
    res["sql"] = None
    return res


if __name__ == "__main__":
    for q in ["What is the oldest co-op building?",
              "Which co-op has the most LPC permits filed?",
              "How many co-ops were built before 1870?",
              "Who designed 137 Greene Street?",
              "Who owns apartment 4B at 100 Greene Street?"]:
        r = answer_routed(q)
        print("=" * 80)
        print(f"Q: {q}\n[mode={r['mode']}]", f"sql={r['sql']}" if r["mode"] == "sql" else "")
        print("A:", r["answer"][:240])
