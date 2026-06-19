"""
Conceptual-query benchmark — where vector retrieval should beat keyword.

These questions use DIFFERENT vocabulary than the corpus ("ornate decorative metal
fronts" vs the data's "Cast Iron"), so lexical search has nothing to match on while
embeddings match meaning. Ground truth is computed deterministically from the LPC
structured fields (material/style/use), so correctness is objective.

Metric: precision@8 — of the top-8 distinct buildings each retriever returns, what
fraction actually satisfy the ground-truth attribute.

Usage:  python evals/run_conceptual.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.retrieval import search, keyword_search

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
K = 8


def ground_truth():
    lpc = pd.read_csv(DATA / "lpc_soho_buildings.csv", dtype={"bbl": str})
    final = set(pd.read_csv(DATA / "soho_coops_final.csv", dtype={"bbl": str})["bbl"])
    lpc = lpc[lpc["bbl"].isin(final)]

    def bbls(pred) -> set:
        return set(lpc[lpc.apply(pred, axis=1)]["bbl"])

    mat = lambda r, vals: str(r.get("mat_prim")) in vals
    contains = lambda r, col, kw: kw in str(r.get(col)).lower()
    return {
        "cast_iron": bbls(lambda r: mat(r, {"Cast Iron", "Iron"})),
        "stone": bbls(lambda r: mat(r, {"Stone", "Marble", "Limestone"})),
        "industrial": bbls(lambda r: contains(r, "use_orig", "industrial") or contains(r, "use_orig", "factory")),
        "neogrec": bbls(lambda r: str(r.get("style_prim")) == "neo-Grec"),
        "warehouse": bbls(lambda r: contains(r, "use_orig", "warehouse")),
        "renaissance": bbls(lambda r: str(r.get("style_prim")) in
                            {"Renaissance Revival", "French Renaissance", "Italianate", "Beaux-Arts"}),
    }


QUESTIONS = [
    ("buildings with ornate decorative metal-fronted facades", "cast_iron"),
    ("co-ops clad in natural masonry stone rather than metal", "stone"),
    ("structures originally built for industrial production", "industrial"),
    ("architecture in a restrained Greek-inspired classical ornamental style", "neogrec"),
    ("loft buildings used for goods storage and distribution", "warehouse"),
    ("elegant European Renaissance-influenced design", "renaissance"),
]


def topk_buildings(rows: list[dict], k: int = K) -> list[str]:
    seen = []
    for r in rows:
        if r["bbl"] not in seen:
            seen.append(r["bbl"])
        if len(seen) >= k:
            break
    return seen


def precision(retrieved: list[str], gt: set) -> float:
    return sum(b in gt for b in retrieved) / len(retrieved) if retrieved else 0.0


def main() -> int:
    gt = ground_truth()
    rows, kw_tot, vec_tot = [], 0.0, 0.0
    print(f"Conceptual benchmark — precision@{K} (keyword vs vector)\n")
    for q, key in QUESTIONS:
        g = gt[key]
        kw = precision(topk_buildings(keyword_search(q, k=30)), g)
        vec = precision(topk_buildings(search(q, k=30)), g)
        kw_tot += kw; vec_tot += vec
        rows.append({"question": q, "attribute": key, "gt_size": len(g),
                     "precision_keyword": round(kw, 2), "precision_vector": round(vec, 2)})
        print(f"  kw {kw:.2f} | vec {vec:.2f}   {q}  (GT={len(g)})")

    n = len(QUESTIONS)
    summ = {"mean_precision_keyword": round(kw_tot / n, 3),
            "mean_precision_vector": round(vec_tot / n, 3), "per_question": rows}
    (ROOT / "results" / "conceptual_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"\nMEAN precision@{K}:  keyword {summ['mean_precision_keyword']}  |  "
          f"vector {summ['mean_precision_vector']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
