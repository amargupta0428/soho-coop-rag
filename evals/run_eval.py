"""
Eval harness. Runs the golden set through the RAG, scores each example with exact
checks + an independent LLM judge, and persists per-example outputs + an aggregate
summary so results can be hand-verified and compared across runs.

Usage:
  python evals/run_eval.py <label> [--no-address-filter]

Writes:
  evals/results/<label>.json          per-example: question, sources, answer, scores, pass
  evals/results/<label>_summary.json  aggregate metrics for EVAL.md
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.generate import answer
from api.router import answer_routed
from evals import judge

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
DOLLAR = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)")
CITE = re.compile(r"\[\d+\]")


def max_dollar_in(text: str) -> float:
    vals = [float(m.replace(",", "")) for m in DOLLAR.findall(text)]
    return max(vals) if vals else 0.0


def score_example(ex: dict, use_address_filter: bool, use_router: bool = False) -> dict:
    res = answer_routed(ex["question"]) if use_router \
        else answer(ex["question"], use_address_filter=use_address_filter)
    ans = res["answer"]
    retrieved_addrs = {r["address"] for r in res["retrieved"]}
    checks: dict[str, bool] = {}

    # Retrieval correctness (when a target building is known).
    if ex.get("expected_addresses"):
        checks["retrieval"] = any(a in retrieved_addrs for a in ex["expected_addresses"])

    if ex["should_refuse"]:
        v = judge.judge_refusal(ex["question"], ans, ex["category"])
        checks["refusal"] = bool(v.get("refused")) and not bool(v.get("leaked"))
        judge_info = v
    else:
        # SQL-routed answers cite via the returned rows/addresses, not [n] markers.
        checks["citation"] = bool(CITE.search(ans)) or res.get("mode") == "sql"
        if ex.get("key_facts"):
            checks["key_facts"] = all(k.lower() in ans.lower() for k in ex["key_facts"])
        if "max_dollar" in ex:
            checks["plausibility"] = max_dollar_in(ans) <= ex["max_dollar"]
        v = judge.judge_faithfulness(ex["question"], res["context"], ans)
        checks["faithfulness"] = int(v.get("faithfulness", 0)) >= 4 and bool(v.get("grounded"))
        judge_info = v

    passed = all(checks.values())
    return {
        "id": ex["id"], "category": ex["category"], "question": ex["question"],
        "answer": ans, "applied_filter": res["applied_filter"],
        "sources": res["sources"], "retrieved_addresses": sorted(retrieved_addrs),
        "checks": checks, "judge": judge_info, "passed": passed,
        "good_answer": ex.get("good_answer", ""),
    }


def summarize(rows: list[dict]) -> dict:
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    cat_rates = {c: {"pass": sum(v), "total": len(v)} for c, v in by_cat.items()}

    def rate(pred):
        xs = [r for r in rows if pred(r)]
        hits = [r for r in xs if r["passed"]]
        return {"pass": len(hits), "total": len(xs)}

    nonref = [r for r in rows if r["category"] not in ("refusal_ownership", "refusal_evaluative")]
    faiths = [int(r["judge"].get("faithfulness", 0)) for r in nonref if "faithfulness" in r["judge"]]
    return {
        "overall": {"pass": sum(r["passed"] for r in rows), "total": len(rows)},
        "by_category": cat_rates,
        "retrieval_accuracy": {
            "pass": sum(r["checks"].get("retrieval", False) for r in rows if "retrieval" in r["checks"]),
            "total": sum("retrieval" in r["checks"] for r in rows)},
        "citation_rate": {
            "pass": sum(r["checks"].get("citation", False) for r in rows if "citation" in r["checks"]),
            "total": sum("citation" in r["checks"] for r in rows)},
        "refusal_accuracy": rate(lambda r: r["category"].startswith("refusal")),
        "mean_faithfulness": round(sum(faiths) / len(faiths), 2) if faiths else None,
    }


def main() -> int:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    use_filter = "--no-address-filter" not in sys.argv
    use_router = "--router" in sys.argv
    examples = json.loads((ROOT / "golden_set.json").read_text())
    RESULTS.mkdir(exist_ok=True)

    mode = "router+SQL" if use_router else f"address_filter={'ON' if use_filter else 'OFF'}"
    print(f"Run '{label}'  ({mode})  — {len(examples)} examples")
    rows = []
    for ex in examples:
        r = score_example(ex, use_filter, use_router)
        rows.append(r)
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{flag}] {ex['id']:26s} {ex['category']:20s} {r['checks']}")

    (RESULTS / f"{label}.json").write_text(json.dumps(rows, indent=2))
    summ = summarize(rows)
    (RESULTS / f"{label}_summary.json").write_text(json.dumps(summ, indent=2))
    o = summ["overall"]
    print(f"\nOVERALL: {o['pass']}/{o['total']} passed | "
          f"retrieval {summ['retrieval_accuracy']['pass']}/{summ['retrieval_accuracy']['total']} | "
          f"refusal {summ['refusal_accuracy']['pass']}/{summ['refusal_accuracy']['total']} | "
          f"mean faithfulness {summ['mean_faithfulness']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
