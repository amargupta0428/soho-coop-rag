"""
Milestone 2, step 1 — Define "SoHo proper" via the official LPC boundary, and pull
the LPC per-building architectural records that seed the RAG corpus.

Source: LPC "Individual Landmark and Historic District Building Database" (Socrata
`gpmc-yuvp`). We take every building whose `hist_dist` is the SoHo-Cast Iron
Historic District or its 2010 Extension — this IS SoHo proper / the historic area
(excludes West SoHo, NoHo, Hudson Square, etc. by definition).

Then we intersect those BBLs with the co-op candidate list from fetch_buildings.py
to produce the canonical set: co-op buildings inside historic SoHo.

Run after fetch_buildings.py.
Out:
  data/lpc_soho_buildings.csv   — all LPC building records in historic SoHo (corpus seed)
  data/soho_coops_final.csv     — THE canonical co-op set (co-ops ∩ historic SoHo)
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pandas as pd

LPC_ENDPOINT = "https://data.cityofnewyork.us/resource/gpmc-yuvp.json"
SOHO_DISTRICTS = [
    "SoHo-Cast Iron Historic District",
    "SoHo-Cast Iron Historic District Extension",
]

# Rich per-building fields that become corpus text / structured metadata.
LPC_FIELDS = [
    "bbl", "bin", "des_addres", "build_nme", "circa", "date_low", "date_high",
    "date_combo", "arch_build", "own_devel", "style_prim", "style_sec",
    "mat_prim", "mat_sec", "use_orig", "build_type", "altered", "notes", "hist_dist",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def clean_bbl(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype(str)


def fetch_lpc() -> pd.DataFrame:
    select = ", ".join(LPC_FIELDS)
    districts = ", ".join(f"'{d}'" for d in SOHO_DISTRICTS)
    where = f"hist_dist in ({districts})"
    rows: list[dict] = []
    limit, offset = 1000, 0
    with httpx.Client(timeout=60.0) as client:
        while True:
            params = {"$select": select, "$where": where, "$limit": limit, "$offset": offset}
            resp = client.get(LPC_ENDPOINT, params=params)
            resp.raise_for_status()
            batch = resp.json()
            rows.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
    df = pd.DataFrame(rows)
    for col in LPC_FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[LPC_FIELDS]
    df["bbl"] = clean_bbl(df["bbl"])
    return df


def main() -> int:
    coops_path = DATA_DIR / "soho_coops.csv"
    if not coops_path.exists():
        print("Run ingest/fetch_buildings.py first.")
        return 1
    coops = pd.read_csv(coops_path, dtype={"bbl": str})

    print(f"Pulling LPC building records for {SOHO_DISTRICTS} ...")
    lpc = fetch_lpc()
    lpc.to_csv(DATA_DIR / "lpc_soho_buildings.csv", index=False)
    print(f"LPC building records in historic SoHo: {len(lpc)} ({lpc['bbl'].nunique()} distinct BBLs)")

    # Canonical set: co-ops whose lot is inside the historic district.
    district_bbls = set(lpc["bbl"].dropna())
    coops["in_historic_soho"] = coops["bbl"].isin(district_bbls)
    final = coops[coops["in_historic_soho"]].copy()

    # Attach the district (original vs extension) each co-op falls in.
    dist_by_bbl = lpc.drop_duplicates("bbl").set_index("bbl")["hist_dist"]
    final["hist_dist"] = final["bbl"].map(dist_by_bbl)

    final = final.sort_values("address").reset_index(drop=True)
    final_path = DATA_DIR / "soho_coops_final.csv"
    final.to_csv(final_path, index=False)

    print("\n=== CANONICAL SET: co-ops in historic SoHo ===")
    print(f"Co-op candidates (ZIP-based):             {len(coops)}")
    print(f"  └─ inside LPC historic district:        {len(final)}")
    print(f"  └─ dropped (outside historic SoHo):     {len(coops) - len(final)}")
    print("\nBy building class:")
    print(final["bldgclass"].value_counts().to_string())
    print("\nBy district:")
    print(final["hist_dist"].value_counts().to_string())
    print(f"\nResidential units (co-ops, historic SoHo): {int(final['unitsres'].sum())}")
    yb = final["yearbuilt"].dropna()
    yb = yb[yb > 0]
    if not yb.empty:
        print(f"Year built: {int(yb.min())}–{int(yb.max())} (median {int(yb.median())})")
    print(f"\nWrote {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
