"""
Milestone 1 — Data foundation.

Produces the canonical, BBL-keyed list of SoHo co-op buildings by querying NYC's
PLUTO tax-lot dataset (Socrata `64uk-42ks`) and filtering to cooperative building
classes within SoHo.

Co-op building classes (DOF building classification codes):
    C6  Walk-up co-op (other than condos)
    C8  Walk-up co-op, converted from loft/warehouse   <- classic SoHo cast-iron lofts
    D0  Elevator co-op, converted from loft/warehouse   <- classic SoHo cast-iron lofts
    D4  Elevator co-op (other than condos)
    R9  Condop (co-op/condo hybrid)

Geographic scope: SoHo has no single official boundary. We pull a transparent
superset (co-op lots in ZIPs 10012 + 10013, Manhattan) and tag each lot with
`in_soho_core` using an approximate SoHo polygon (Houston St N, Canal St S,
Lafayette/Centre E, 6th Ave / West Broadway W). The precise LPC Cast-Iron Historic
District polygon is applied in a later step.

Run:  python ingest/fetch_buildings.py
Out:  data/soho_coops.csv, data/soho_coops.json (+ a console summary)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

PLUTO_ENDPOINT = "https://data.cityofnewyork.us/resource/64uk-42ks.json"

COOP_CLASSES = ["C6", "C8", "D0", "D4", "R9"]
SOHO_ZIPS = [10012, 10013]

# Fields we keep from PLUTO (Socrata column names are lowercase).
FIELDS = [
    "bbl", "borough", "block", "lot", "cd", "bldgclass", "landuse",
    "ownername", "address", "zipcode", "numfloors", "unitsres", "unitstotal",
    "yearbuilt", "lotarea", "bldgarea", "latitude", "longitude",
]

# Approximate SoHo bounding box (decimal degrees). Generous on purpose; used only
# as a `in_soho_core` flag, not a hard filter.
SOHO_BBOX = {"lat_min": 40.7185, "lat_max": 40.7270, "lng_min": -74.0055, "lng_max": -73.9955}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fetch_pluto() -> list[dict]:
    select = ", ".join(FIELDS)
    classes = ", ".join(f"'{c}'" for c in COOP_CLASSES)
    zips = ", ".join(str(z) for z in SOHO_ZIPS)
    where = f"bldgclass in ({classes}) AND zipcode in ({zips})"

    headers = {}
    token = os.environ.get("SOCRATA_APP_TOKEN")
    if token:
        headers["X-App-Token"] = token

    rows: list[dict] = []
    limit, offset = 1000, 0
    with httpx.Client(timeout=60.0, headers=headers) as client:
        while True:
            params = {"$select": select, "$where": where, "$limit": limit, "$offset": offset}
            resp = client.get(PLUTO_ENDPOINT, params=params)
            resp.raise_for_status()
            batch = resp.json()
            rows.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
    return rows


def in_soho_core(row: pd.Series) -> bool:
    try:
        lat, lng = float(row["latitude"]), float(row["longitude"])
    except (TypeError, ValueError):
        return False
    b = SOHO_BBOX
    return b["lat_min"] <= lat <= b["lat_max"] and b["lng_min"] <= lng <= b["lng_max"]


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    print(f"Querying PLUTO for co-op classes {COOP_CLASSES} in ZIPs {SOHO_ZIPS} ...")
    rows = fetch_pluto()
    if not rows:
        print("No rows returned — check the Socrata endpoint / filters.", file=sys.stderr)
        return 1

    df = pd.DataFrame(rows)
    for col in FIELDS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[FIELDS]

    # BBL is the primary join key across every NYC dataset — keep it as a clean
    # 10-digit string, never a float (which would mangle joins downstream).
    df["bbl"] = pd.to_numeric(df["bbl"], errors="coerce").astype("Int64").astype(str)

    # Numeric coercion for the fields we reason about.
    for col in ["yearbuilt", "unitsres", "unitstotal", "numfloors", "latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["in_soho_core"] = df.apply(in_soho_core, axis=1)
    df = df.sort_values(["in_soho_core", "address"], ascending=[False, True]).reset_index(drop=True)

    csv_path = DATA_DIR / "soho_coops.csv"
    json_path = DATA_DIR / "soho_coops.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(df.to_dict(orient="records"), indent=2))

    # --- Summary ---
    core = df[df["in_soho_core"]]
    print("\n=== SoHo co-op building list ===")
    print(f"Total co-op lots (ZIP 10012/10013):      {len(df)}")
    print(f"Within SoHo-core bounding box:            {len(core)}")
    print(f"Distinct BBLs:                            {df['bbl'].nunique()}")
    print("\nBy building class (all):")
    print(df["bldgclass"].value_counts().to_string())
    print("\nBy ZIP (all):")
    print(df["zipcode"].value_counts().to_string())
    print("\nBy building class (SoHo-core only):")
    print(core["bldgclass"].value_counts().to_string())
    yb = df["yearbuilt"].dropna()
    yb = yb[yb > 0]
    if not yb.empty:
        print(f"\nYear built range: {int(yb.min())}–{int(yb.max())} (median {int(yb.median())})")
    print(f"\nWrote {csv_path}")
    print(f"Wrote {json_path}")
    print("\nSoHo-core sample:")
    cols = ["bbl", "address", "bldgclass", "yearbuilt", "unitsres", "ownername"]
    print(core[cols].head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
