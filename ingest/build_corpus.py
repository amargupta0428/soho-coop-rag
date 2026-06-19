"""
Milestone 3, step 2 — Assemble per-building documents, embed them, index in pgvector.

For each of the 116 co-ops we gather its scattered records into a handful of
readable, self-contained sections (overview / architecture / violations /
complaints / work & permits / market). Each section is one retrieval chunk,
tagged with its BBL and doc_type. Chunks are embedded with OpenAI and stored in
the `chunks` table with an HNSW vector index.

This is the "semantic layer" — only the unstructured narrative is embedded; the
structured tables (loaded by load_structured.py) stay as SQL.

Run after load_structured.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REC = DATA_DIR / "records"
EMBED_DIM = 1536
CLASS = {"C6": "walk-up cooperative", "C8": "walk-up cooperative (converted loft/warehouse)",
         "D0": "elevator cooperative (converted loft/warehouse)", "D4": "elevator cooperative",
         "R9": "condop (co-op/condo hybrid)"}


def rd(name: str) -> pd.DataFrame:
    p = REC / f"{name}.csv"
    return pd.read_csv(p, dtype={"bbl": str}) if p.exists() else pd.DataFrame()


def top_values(series: pd.Series, n: int = 6) -> str:
    series = series.dropna().astype(str).str.strip()
    series = series[series != ""]
    if series.empty:
        return ""
    vc = series.value_counts().head(n)
    return "; ".join(f"{k} ({v})" if v > 1 else k for k, v in vc.items())


def money(x) -> str:
    try:
        return f"${int(float(x)):,}"
    except (ValueError, TypeError):
        return str(x)


def build_sections(bbl, b, lpc, data) -> list[tuple[str, str]]:
    addr = b["address"]
    secs: list[tuple[str, str]] = []

    # 1) Overview
    cls = CLASS.get(b.get("bldgclass"), b.get("bldgclass", ""))
    yr = "" if pd.isna(b.get("yearbuilt")) else f", built in {int(b['yearbuilt'])}"
    units = "" if pd.isna(b.get("unitsres")) else f" It has {int(b['unitsres'])} residential units."
    secs.append(("overview",
        f"{addr} (BBL {bbl}) is a {cls}{yr}, located in the {b.get('hist_dist','SoHo-Cast Iron Historic District')}. "
        f"The cooperative corporation of record is {b.get('ownername','unknown')}.{units}"))

    # 2) Architecture (LPC, may be several building records per lot)
    rows = lpc[lpc["bbl"] == bbl]
    if not rows.empty:
        parts = []
        for _, r in rows.iterrows():
            seg = f"{r.get('des_addres', addr)}"
            if pd.notna(r.get("arch_build")):
                seg += f", designed/built by {r['arch_build']}"
            if pd.notna(r.get("date_combo")):
                seg += f" ({r['date_combo']})"
            extras = [str(r[k]) for k in ("style_prim", "mat_prim", "use_orig") if pd.notna(r.get(k))]
            if extras:
                seg += f". Style/material/original use: {', '.join(extras)}"
            if pd.notna(r.get("notes")) and str(r["notes"]).strip():
                seg += f". {r['notes']}"
            parts.append(seg)
        secs.append(("architecture", f"Architecture and history of {addr}: " + " | ".join(parts)))

    # 3) Violations
    hv, dv, ev = (data[k][data[k]["bbl"] == bbl] if not data[k].empty else pd.DataFrame()
                  for k in ("hpd_violations", "dob_violations", "ecb_violations"))
    if len(hv) + len(dv) + len(ev):
        txt = f"Violation history for {addr}: {len(hv)} HPD housing violations, {len(dv)} DOB violations, {len(ev)} ECB violations. "
        if not hv.empty and "novdescription" in hv:
            s = top_values(hv["novdescription"], 4)
            if s:
                txt += f"Notable HPD violations: {s}. "
        if not ev.empty and "violation_description" in ev:
            s = top_values(ev["violation_description"], 4)
            if s:
                txt += f"Notable ECB violations: {s}. "
        secs.append(("violations", txt))

    # 4) Complaints + 311
    hc, dc, s311 = (data[k][data[k]["bbl"] == bbl] if not data[k].empty else pd.DataFrame()
                    for k in ("hpd_complaints", "dob_complaints", "srv_311"))
    if len(hc) + len(dc) + len(s311):
        txt = f"Complaints for {addr}: "
        if not hc.empty:
            txt += f"{len(hc)} HPD complaints ({top_values(hc.get('major_category', pd.Series([])), 4)}). "
        if not dc.empty:
            txt += f"{len(dc)} DOB complaints ({top_values(dc.get('complaint_category', pd.Series([])), 4)}). "
        if not s311.empty:
            txt += f"{len(s311)} 311 service requests ({top_values(s311.get('complaint_type', pd.Series([])), 6)}). "
        secs.append(("complaints", txt))

    # 5) Work & permits
    jobs, perm = (data[k][data[k]["bbl"] == bbl] if not data[k].empty else pd.DataFrame()
                  for k in ("dob_jobs", "lpc_permits"))
    if len(jobs) + len(perm):
        txt = f"Construction and landmark work at {addr}: "
        if not jobs.empty:
            txt += f"{len(jobs)} DOB job filings ({top_values(jobs.get('job_type', pd.Series([])), 4)}). "
        if not perm.empty:
            txt += f"{len(perm)} LPC landmark permits. Approved work types: {top_values(perm.get('worktypes', pd.Series([])), 6)}. "
        secs.append(("work_permits", txt))

    # 6) Market (sales + assessment)
    sales, assess = (data[k][data[k]["bbl"] == bbl] if not data[k].empty else pd.DataFrame()
                     for k in ("dof_sales", "dof_assessment"))
    bits = []
    if not sales.empty and "sale_price" in sales:
        s = sales.copy()
        s["sale_price"] = pd.to_numeric(s["sale_price"], errors="coerce")
        # Keep plausible arms-length transactions only. DOF sales include nominal
        # transfers ($0–$10 related-party deals) and bulk/portfolio sales recorded
        # against one BBL (e.g. a $79M sale that is really a multi-building package),
        # neither of which reflects this building's value. Band them out.
        ARMS_LENGTH_MIN, ARMS_LENGTH_MAX = 100_000, 30_000_000
        s = s[(s["sale_price"] >= ARMS_LENGTH_MIN) & (s["sale_price"] <= ARMS_LENGTH_MAX)]
        s = s.sort_values("sale_date")
        if not s.empty:
            recent = "; ".join(f"{str(d)[:10]}: {money(p)}" for d, p in
                               zip(s["sale_date"].tail(4), s["sale_price"].tail(4)))
            bits.append(f"Recorded building-level sales — {recent}")
    if not assess.empty and "fullval" in assess:
        a = assess.copy()
        a["fullval"] = pd.to_numeric(a["fullval"], errors="coerce")
        a = a.dropna(subset=["fullval"]).sort_values("year")
        if not a.empty:
            bits.append(f"Most recent DOF market valuation: {money(a['fullval'].iloc[-1])} ({a['year'].iloc[-1]})")
    if bits:
        secs.append(("market", f"Market data for {addr}: " + ". ".join(bits) +
                     ". (Note: individual co-op unit sales transfer as shares and are not in public deed records.)"))

    return secs


def main() -> int:
    buildings = pd.read_csv(DATA_DIR / "soho_coops_final.csv", dtype={"bbl": str})
    lpc = pd.read_csv(DATA_DIR / "lpc_soho_buildings.csv", dtype={"bbl": str})
    data = {k: rd(k) for k in ["hpd_violations", "dob_violations", "ecb_violations",
                               "hpd_complaints", "dob_complaints", "srv_311",
                               "dob_jobs", "lpc_permits", "dof_sales", "dof_assessment"]}

    chunks = []
    for _, b in buildings.iterrows():
        for doc_type, content in build_sections(b["bbl"], b, lpc, data):
            chunks.append((b["bbl"], doc_type, content))

    # Additive unstructured layer: LPC designation-report prose (partial coverage).
    # This is the rich natural-language text where semantic retrieval beats keyword.
    narr_path = DATA_DIR / "lpc_narratives.csv"
    if narr_path.exists():
        nd = pd.read_csv(narr_path, dtype={"bbl": str})
        for _, r in nd.iterrows():
            chunks.append((r["bbl"], "designation_narrative", r["text"]))
        print(f"Added {len(nd)} designation-report narrative chunks.")

    print(f"Assembled {len(chunks)} chunks across {buildings['bbl'].nunique()} buildings.")

    # Embed in batches.
    oc = OpenAI(api_key=config.require("OPENAI_API_KEY"))
    vectors = []
    B = 100
    for i in range(0, len(chunks), B):
        batch = [c[2] for c in chunks[i:i + B]]
        resp = oc.embeddings.create(model=config.EMBED_MODEL, input=batch)
        vectors.extend([d.embedding for d in resp.data])
        print(f"  embedded {min(i + B, len(chunks))}/{len(chunks)}")

    # Index into pgvector.
    with psycopg.connect(config.DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS chunks")
            cur.execute(f"""
                CREATE TABLE chunks (
                    id SERIAL PRIMARY KEY,
                    bbl TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({EMBED_DIM})
                )""")
            for (bbl, doc_type, content), vec in zip(chunks, vectors):
                cur.execute("INSERT INTO chunks (bbl, doc_type, content, embedding) VALUES (%s,%s,%s,%s)",
                            (bbl, doc_type, content, vec))
            cur.execute("CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops)")
            cur.execute("CREATE INDEX ix_chunks_bbl ON chunks(bbl)")
        conn.commit()

    print(f"\nIndexed {len(chunks)} chunks into pgvector (table: chunks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
