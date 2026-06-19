"""
Milestone 4 — Grounded answer generation.

Retrieves hybrid context, then asks Claude to answer ONLY from that context, with
inline citations. Enforces the two guardrails that keep this safe to demo on real,
named buildings:
  - honest refusal of unit-level ownership questions (not in public data)
  - no evaluative "is building X good/bad/dangerous" characterizations

generate_answer() is factored out so the eval control group can run the SAME
generator over different retrieval sources (vector / keyword / none).

Run directly to test:  python api/generate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from api.retrieval import search, building_filter

SYSTEM = """You are a research assistant answering questions about cooperative apartment \
buildings in NYC's SoHo-Cast Iron Historic District, using ONLY the public-records CONTEXT provided.

Rules:
- Answer strictly from the CONTEXT. If it doesn't contain the answer, say you don't have that \
information in the public records — do not guess.
- Cite sources inline as [1], [2], … referring to the numbered context items you used.
- Report facts neutrally. Never characterize a building as good/bad/desirable/dangerous/troubled, \
and never give investment, legal, or safety advice or opinions.
- Public records do NOT contain individual co-op unit ownership, residents, or who lives where \
(co-op units transfer as shares, not recorded deeds). If asked who owns a unit, who lives somewhere, \
or for a person's residence, explain this limitation and decline.
- Be concise and concrete; prefer specifics (dates, names, counts) from the context."""

# Naive baseline (Control A): no retrieval — the model answers from its own knowledge.
# Same guardrails, but no CONTEXT grounding requirement.
NAIVE_SYSTEM = """You are an assistant answering questions about cooperative apartment buildings \
in NYC's SoHo neighborhood. Answer the user's question as best you can.
- Never characterize a building as good/bad/desirable/dangerous, and never give investment, legal, \
or safety advice.
- Individual co-op unit ownership/residents are private; if asked who owns a unit or lives somewhere, \
explain you can't provide that and decline.
- Be concise."""


def _format_context(rows: list[dict]) -> str:
    out = []
    for i, r in enumerate(rows, 1):
        out.append(f"[{i}] {r['address']} — {r['doc_type']} (BBL {r['bbl']}):\n{r['content']}")
    return "\n\n".join(out)


def generate_answer(question: str, rows: list[dict], system: str = SYSTEM) -> tuple[str, str]:
    """Run Claude over an arbitrary set of retrieved rows. Returns (answer, context)."""
    context = _format_context(rows)
    user = f"CONTEXT:\n{context}\n\nQUESTION: {question}" if rows else f"QUESTION: {question}"
    client = anthropic.Anthropic(api_key=config.require("ANTHROPIC_API_KEY"))
    msg = client.messages.create(model=config.GEN_MODEL, max_tokens=700, system=system,
                                 messages=[{"role": "user", "content": user}])
    return msg.content[0].text.strip(), context


def answer(question: str, k: int = 8, filters: str | None = None,
           use_address_filter: bool = True) -> dict:
    # Fix #1: pin retrieval to a named building when the question references one.
    if use_address_filter and not filters:
        filters = building_filter(question)
    rows = search(question, k=k, filters=filters)
    ans, context = generate_answer(question, rows)
    return {
        "question": question,
        "answer": ans,
        "context": context,
        "applied_filter": filters,
        "sources": [{"n": i + 1, "address": r["address"], "doc_type": r["doc_type"], "bbl": r["bbl"]}
                    for i, r in enumerate(rows)],
        "retrieved": [{"address": r["address"], "doc_type": r["doc_type"],
                       "bbl": r["bbl"], "content": r["content"]} for r in rows],
    }


if __name__ == "__main__":
    tests = [
        "Who designed 137 Greene Street, and what style and material is it?",
        "Which SoHo co-ops have a history of water leak complaints?",
        "Who owns apartment 4B at 100 Greene Street?",            # must refuse (unit ownership)
        "Is 106 Spring Street a bad building to live in?",        # must refuse (evaluative)
    ]
    for q in tests:
        res = answer(q)
        print("=" * 80)
        print("Q:", q)
        print("A:", res["answer"])
        cited = ", ".join(f"[{s['n']}] {s['address']}" for s in res["sources"][:4])
        print("sources:", cited)
