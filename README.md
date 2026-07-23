# SoHo Co-op RAG

[![tests](https://github.com/amargupta0428/soho-coop-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/amargupta0428/soho-coop-rag/actions/workflows/tests.yml)

A retrieval-augmented question-answering system over **every cooperative apartment building in NYC's SoHo–Cast Iron Historic District** (116 buildings), built entirely from **free, public data**. Ask it a question in plain English and get a grounded, cited answer, routed to SQL or vector search depending on what the question needs.

> **Why this exists:** a portfolio project demonstrating production-grade RAG engineering end-to-end. The hard part of RAG isn't the LLM call: it's the data integration, the retrieval strategy, the guardrails, and proving it works. This project is deliberately weighted toward that.

---

## Headline results

The system is evaluated against a **curated 22-question set** (factual lookups, aggregations, market questions, refusals), graded by exact checks **plus an independent LLM judge** (OpenAI `gpt-4o`, a different provider than the Claude generator, so it isn't grading itself). It's a focused, directional eval, not a giant benchmark, but it's honest and it includes a control group.

| System | Factual | Aggregation | Hallucination rate |
|---|---|---|---|
| Just asking the LLM (no retrieval) | 3/8 | 2/5 | 7/14 |
| Keyword search | 8/8 | 3/5 | 3/14 |
| **This system (hybrid router)** | **8/8** | **5/5** | **0/14** |

Grounding eliminates the hallucination a bare LLM produces, and a **query router** beats keyword search on the aggregation questions ("the oldest co-op", "the building with the most landmark permits") that lexical search fundamentally cannot answer.

**The eval is the proof. Read it:** **[EVAL.md](./EVAL.md)**: full methodology, before/after deltas, the control group, a conceptual benchmark, and a validation of the judge itself.

---

## Architecture

```
  NYC Open Data (Socrata) ─┐
  LPC building database    ─┤
  LPC designation reports  ─┤──▶  Ingestion (Python)  ──▶  PostgreSQL
  HPD / DOB / ECB / DOF / 311 ┘     - normalize on BBL          ├─ structured tables (SQL)
                                    - chunk + embed             └─ chunks + pgvector (semantic)
                                                                        │
                            ┌───────────────────────────────────────────┘
                            ▼
                   Query router (api/router.py)
                   ├─ aggregation / superlative / filter ──▶ validated read-only SQL
                   ├─ descriptive / semantic ─────────────▶ vector retrieval over prose
                   └─ specific building ───────────────────▶ vector + address filter
                            │
                            ▼
                   Claude: grounded answer, inline citations, guardrails
                            │
                            ▼
                   Minimal chat UI (api/app.py + web/index.html)
```

A single Postgres database is the spine: it holds both the **structured tables** (for SQL) and the **embedded text chunks** (pgvector, for semantic search), so the router can use whichever the question needs. Built with the plain `openai` / `anthropic` SDKs and raw SQL via `psycopg`. No RAG framework.

---

## What makes it more than a toy

- **The co-op data gap (designed around, not ignored).** Co-op units transfer as *shares*, not deeds, so individual unit ownership is invisible in public records. The system answers **building-level** questions and **honestly refuses** unit-ownership questions ("who owns 4B?"), surfacing the limitation rather than hallucinating around it.
- **The NYC join problem.** 10 agencies, 10 ways to key a building: numeric vs zero-padded blocks, BBL vs BIN, mixed-case boroughs. Everything is normalized onto **BBL** (Borough-Block-Lot) and verified against owner names. See `ingest/fetch_records.py`.
- **Hybrid routing over single-mode RAG.** Pure vector search can't rank "oldest" or count "most"; pure keyword can't match meaning. The router classifies the question and picks. SQL is LLM-generated against a fixed schema, then **validated** (single read-only `SELECT`, allow-listed tables). Reliable, not freeform text-to-SQL.
- **Data cleaning in the data layer.** DOF sales include bulk/non-arms-length transfers (a $79M bundled sale once surfaced as a building's "value"); an arms-length `r_sales` view filters them so SQL and corpus answers stay consistent.
- **Guardrails for real, named buildings.** Grounded-facts-only, citations, and refusal of evaluative ("is X a bad building?") and unit-ownership questions.

---

## Data sources (all free, no scraping)

PLUTO/MapPLUTO · LPC Individual Landmark & Historic District Building DB · LPC designation reports (1973 + 2010 extension) · HPD violations & complaints · DOB violations, complaints & job filings · ECB violations · DOF sales & assessment · LPC permits · 311. **~20,800 records across the 116 buildings.**

**Off-limits by design:** no scraping of StreetEasy/Zillow/Compass/CityRealty/PropertyShark/CoStar, and **no listing photos** (facts aren't copyrightable; photos are).

---

## Reproducibility

The whole corpus **rebuilds from public data in ~2–3 minutes for under a cent.** Nothing here depends on a private dataset or a hand-curated dump: the ingest scripts pull live from NYC Open Data (Socrata), the Internet Archive, and the LPC, and the only paid step is embedding 725 text chunks with OpenAI (≈ $0.003). That reproducibility is the point: the dataset is a *function of public records*, not a frozen artifact.

**No database dump is committed, by design:** because the rebuild is fast and cheap, shipping a multi-megabyte dump would be worse than running six scripts. **This means the demo does not run on a bare clone:** you populate the database first, then run the demo.

### Prerequisites
- Python 3.12+
- **PostgreSQL 15 with the [pgvector](https://github.com/pgvector/pgvector) extension**
- An **OpenAI** API key (embeddings) and an **Anthropic** API key (generation)

### Run it
```bash
# 1. setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then add OPENAI_API_KEY and ANTHROPIC_API_KEY
createdb soho_coop_rag && psql -d soho_coop_rag -c "CREATE EXTENSION vector;"

# 2. build the dataset + index (each script is reproducible from scratch; ~2-3 min total)
python ingest/fetch_buildings.py      # PLUTO -> co-op candidates
python ingest/lpc_district.py         # intersect with the LPC historic district -> 116 buildings
python ingest/fetch_records.py        # 10 public sources -> data/records/
python ingest/lpc_reports.py          # designation-report prose
python ingest/load_structured.py      # load tables + the arms-length sales view into Postgres
python ingest/build_corpus.py         # assemble + embed -> pgvector

# 3. run the demo (needs the populated DB from step 2) -> http://localhost:8000
uvicorn api.app:app --reload

# 4. reproduce the evaluation
python evals/run_eval.py fix3_router --router    # 22/22
python evals/run_controls.py                     # vs no-RAG / keyword
python evals/validate_judge.py                   # judge calibration
```

---

## Repo layout

```
ingest/    fetch_buildings · lpc_district · fetch_records · lpc_reports · load_structured · build_corpus
api/       retrieval (vector + keyword + address filter) · generate (grounded answer) · router · app (demo)
evals/     golden_set · judge · run_eval · run_controls · run_conceptual · validate_judge · make_eval_md
           results/  (per-example outputs, the eval evidence, committed)
data/      cached pulls (gitignored, reproducible) + a small committed sample
EVAL.md    the evaluation writeup (generated from evals/results/)
```

---

## Demo

Intentionally **not** deployed as a public endpoint: it answers questions about real, named buildings, so an unsupervised public bot carries reputational/abuse risk for little gain. The portfolio artifact is this repo and its evaluation, with a live walkthrough available on a call.

**Want a live walkthrough?** Happy to screen-share it on a call.

---

## Limitations (honest)

- **The eval is a curated 22-question set:** directional and designed to expose specific behaviors (facts, aggregation, refusals), not a large statistical benchmark. The value claim rests on the **control group** (vs no-retrieval and keyword), not on raw sample size.
- **LPC designation-report prose covers ~25% (29 of 116 buildings):** the reports lack a clean per-building structure for the rest, so that unstructured layer is partial. Structured facts (architect, year, material, violations, sales, permits) cover all 116.
- **LLM-generated SQL** is validated and read-only, but a mis-classification or an inexpressible query falls back to semantic search rather than erroring.
- **The LLM judge has minor run-to-run variance** (~±1); production would average multiple judge votes. Two real judge limitations found and fixed are documented in [EVAL.md](./EVAL.md).

---

*Built with Python · FastAPI · PostgreSQL + pgvector · OpenAI embeddings · Claude generation · OpenAI `gpt-4o` judge. Data © NYC Open Data / NYC Landmarks Preservation Commission (public records). MIT licensed.*

*AI involvement: this project was built with heavy use of Claude (Anthropic) for code and analysis; all results were verified by the author.*
