"""
Milestone 3, step 1 — Load the structured data into Postgres AS-IS.

This is the "just use the data" layer: the canonical building list + every raw
record CSV becomes a Postgres table, queryable with plain SQL for structured
questions ("co-ops that sold above $5M", "buildings built before 1870"). No
embeddings here — that's only for the unstructured text (step 2).

Run after the ingest/fetch_*.py scripts.
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ENGINE = create_engine(config.DATABASE_URL.replace("postgresql://", "postgresql+psycopg://"))


def load_csv(path: Path, table: str) -> int:
    df = pd.read_csv(path, dtype={"bbl": str})
    df.to_sql(table, ENGINE, if_exists="replace", index=False)
    return len(df)


def main() -> int:
    # Canonical buildings table.
    n = load_csv(DATA_DIR / "soho_coops_final.csv", "buildings")
    print(f"  buildings                {n:6d} rows")

    # LPC per-building architectural records (corpus seed; also queryable).
    n = load_csv(DATA_DIR / "lpc_soho_buildings.csv", "lpc_buildings")
    print(f"  lpc_buildings            {n:6d} rows")

    # Every record source -> its own table r_<key>.
    for path in sorted(glob.glob(str(DATA_DIR / "records" / "*.csv"))):
        base = os.path.basename(path)
        if base.startswith("_"):
            continue
        key = base[:-4]
        n = load_csv(Path(path), f"r_{key}")
        print(f"  r_{key:22s} {n:6d} rows")

    # Helpful indexes for the SQL-filter side of hybrid retrieval.
    with ENGINE.begin() as conn:
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_buildings_bbl ON buildings(bbl)"))
        for tbl in ["r_dof_sales", "r_dof_assessment", "r_hpd_violations",
                    "r_dob_violations", "r_ecb_violations", "r_lpc_permits"]:
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{tbl}_bbl ON {tbl}(bbl)"))
        # Arms-length sales view: the data-layer cleaning so SQL-routed and corpus
        # answers both exclude bulk/non-arms-length outliers consistently.
        conn.execute(text("CREATE OR REPLACE VIEW r_sales AS SELECT bbl, sale_date, "
                          "sale_price, building_class_at_time_of FROM r_dof_sales "
                          "WHERE sale_price BETWEEN 100000 AND 30000000"))

    print("\nStructured layer loaded into Postgres (db: soho_coop_rag).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
