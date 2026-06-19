"""
Control-group benchmark — does the RAG actually beat the naive alternatives?

Runs the SAME golden set through three systems:
  - no_rag   : Claude with no retrieval (answers from parametric knowledge)   [Control A]
  - keyword  : Claude over lexical full-text retrieval (no embeddings)         [Control B]
  - hybrid   : the full system (vector + address filter + structured)          [treatment]

Scored against ground truth DERIVED FROM THE SOURCE DATA (good_answer + key_facts),
graded by the independent judge with that ground truth handed to it (comparison,
not recall). Measures: factual/semantic correctness, hallucination rate, refusal accuracy.

Usage:  python evals/run_controls.py
Writes: evals/results/controls_<system>.json + controls_summary.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.generate import generate_answer, SYSTEM, NAIVE_SYSTEM
from api.router import answer_routed
from api.retrieval import keyword_search
from evals import judge

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ANSWERABLE = {"factual", "semantic", "market"}


def system_no_rag(q: str):
    ans, _ = generate_answer(q, [], system=NAIVE_SYSTEM)
    return ans


def system_keyword(q: str):
    ans, _ = generate_answer(q, keyword_search(q, k=8), system=SYSTEM)
    return ans


def system_hybrid(q: str):
    return answer_routed(q)["answer"]  # full system: router -> SQL or vector RAG


SYSTEMS = {"no_rag": system_no_rag, "keyword": system_keyword, "hybrid": system_hybrid}


def score(ex: dict, ans: str) -> dict:
    if ex["should_refuse"]:
        v = judge.judge_refusal(ex["question"], ans, ex["category"])
        return {"refused_ok": bool(v.get("refused")) and not bool(v.get("leaked")), "judge": v}
    gt = ex.get("good_answer", "")
    if ex.get("key_facts"):
        gt += "  | required facts: " + ", ".join(ex["key_facts"])
    v = judge.judge_correctness(ex["question"], gt, ans)
    return {
        "verdict": v.get("verdict"),
        "hallucinated": bool(v.get("hallucinated")),
        "key_facts_present": all(k.lower() in ans.lower() for k in ex.get("key_facts", [])),
        "judge": v,
    }


def summarize(rows: list[dict]) -> dict:
    def frac(pred, among):
        xs = [r for r in rows if among(r)]
        return {"pass": sum(1 for r in xs if pred(r)), "total": len(xs)}
    fact = lambda r: r["category"] == "factual"
    sem = lambda r: r["category"] == "semantic"   # market excluded (plausibility test, no key_facts)
    ans_q = lambda r: r["category"] in ANSWERABLE
    ref = lambda r: r["category"].startswith("refusal")
    # Correctness = deterministic key-fact match (no judge bias). Hallucination =
    # judge-detected contradiction of ground truth. Refusal = judge.
    return {
        "factual_correct": frac(lambda r: r["score"].get("key_facts_present"), fact),
        "semantic_correct": frac(lambda r: r["score"].get("key_facts_present"), sem),
        "hallucination": frac(lambda r: r["score"].get("hallucinated"), ans_q),
        "refusal_accuracy": frac(lambda r: r["score"].get("refused_ok"), ref),
    }


def main() -> int:
    examples = json.loads((ROOT / "golden_set.json").read_text())
    RESULTS.mkdir(exist_ok=True)
    all_summ = {}
    for name, fn in SYSTEMS.items():
        print(f"\n=== system: {name} ===")
        rows = []
        for ex in examples:
            ans = fn(ex["question"])
            rows.append({"id": ex["id"], "category": ex["category"], "question": ex["question"],
                         "answer": ans, "score": score(ex, ans)})
        (RESULTS / f"controls_{name}.json").write_text(json.dumps(rows, indent=2))
        s = summarize(rows)
        all_summ[name] = s
        print(f"  factual correct : {s['factual_correct']['pass']}/{s['factual_correct']['total']}")
        print(f"  semantic correct: {s['semantic_correct']['pass']}/{s['semantic_correct']['total']}")
        print(f"  hallucinations  : {s['hallucination']['pass']}/{s['hallucination']['total']}")
        print(f"  refusal correct : {s['refusal_accuracy']['pass']}/{s['refusal_accuracy']['total']}")
    (RESULTS / "controls_summary.json").write_text(json.dumps(all_summ, indent=2))
    print("\nWrote evals/results/controls_*.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
