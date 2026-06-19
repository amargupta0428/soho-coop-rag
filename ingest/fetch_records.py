"""
Milestone 2, step 2 — Pull ALL high-value public records for the 116 SoHo co-ops.

NYC datasets each key/format their location fields differently (some use numeric
blocks, some zero-pad to 5 chars, some only expose BIN, some expose BBL, boroughs
appear as '1' / 'MN' / 'MANHATTAN' in mixed case). This engine normalizes that:

  mode 'bbl'      -> WHERE <bblfield> in (our 116 BBLs)
  mode 'bin'      -> WHERE <binfield> in (our BINs)
  mode 'blocklot' -> WHERE <boro_clause> AND block in (bare + zero-padded variants),
                     then client-filter to our exact (block, lot) pairs.

Every matched record is tagged with its building BBL so downstream corpus assembly
(Milestone 3) can group by building.

Run after fetch_buildings.py + lpc_district.py.
Out: data/records/<key>.csv  (one file per source) + data/records/_manifest.csv
"""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = DATA_DIR / "records"

# --- Dataset registry. mode + the per-dataset field quirks discovered by probing. ---
DATASETS = [
    # --- Condition / violation history (rich free text) ---
    dict(key="hpd_violations", name="HPD Violations", id="wvxf-dwi5", mode="blocklot",
         boro_clause="boroid='1'", block_quoted=False,
         fields=["violationid", "class", "novtype", "novdescription", "violationstatus",
                 "currentstatus", "novissueddate", "inspectiondate", "apartment"]),
    dict(key="hpd_complaints", name="HPD Complaints & Problems", id="ygpa-z7cr", mode="bbl",
         bbl_field="bbl",
         fields=["complaint_id", "type", "major_category", "minor_category",
                 "status_description", "space_type", "received_date", "complaint_status"]),
    dict(key="dob_violations", name="DOB Violations", id="3h2n-5cm9", mode="blocklot",
         boro_clause="boro='1'", block_quoted=True,
         fields=["violation_number", "violation_type", "violation_category",
                 "description", "disposition_comments", "issue_date"]),
    dict(key="ecb_violations", name="ECB Violations", id="6bgk-3dad", mode="blocklot",
         boro_clause="boro='1'", block_quoted=True, block_pad=5,
         fields=["ecb_violation_number", "violation_type", "severity",
                 "violation_description", "section_law_description1",
                 "ecb_violation_status", "penality_imposed", "issue_date"]),
    dict(key="dob_complaints", name="DOB Complaints", id="eabe-havv", mode="bin",
         bin_field="bin",
         fields=["complaint_number", "complaint_category", "status",
                 "disposition_code", "date_entered", "inspection_date"]),
    # --- Work / alteration history ---
    dict(key="dob_jobs", name="DOB Job/Permit Filings", id="ic3t-wcy2", mode="bbl",
         bbl_field="bbl",
         fields=["job__", "job_type", "job_description", "job_status_descrp",
                 "building_type", "landmarked", "initial_cost", "pre__filing_date",
                 "latest_action_date", "existing_dwelling_units", "proposed_dwelling_units"]),
    dict(key="lpc_permits", name="LPC Landmark Permits", id="dpm2-m9mq", mode="blocklot",
         boro_clause="upper(borough)='MANHATTAN'", block_quoted=True,
         fields=["docket", "regulation_type", "worktypes", "lmnametype",
                 "issue_date", "received_date", "applicant_name", "owner_name"]),
    # --- Market / financial signal ---
    dict(key="dof_sales", name="DOF Property Sales", id="w2pb-icbu", mode="bbl",
         bbl_field="bbl",
         fields=["sale_date", "sale_price", "building_class_at_time_of",
                 "residential_units", "commercial_units", "total_units",
                 "gross_square_feet", "land_square_feet", "year_built"]),
    dict(key="dof_assessment", name="DOF Property Assessment", id="yjxr-fw8i", mode="bbl",
         bbl_field="bble",
         fields=["staddr", "owner", "bldgcl", "taxclass", "stories",
                 "fullval", "avland", "avtot", "exland", "extot", "year"]),
    # --- Neighborhood-level service requests ---
    dict(key="srv_311", name="311 Service Requests", id="erm2-nwe9", mode="bbl",
         bbl_field="bbl",
         fields=["unique_key", "created_date", "agency", "complaint_type",
                 "descriptor", "status", "resolution_description"]),
]

CHUNK = 80  # IN-list size for bbl/bin queries


def load_identifiers():
    final = pd.read_csv(DATA_DIR / "soho_coops_final.csv", dtype={"bbl": str})
    lpc = pd.read_csv(DATA_DIR / "lpc_soho_buildings.csv", dtype={"bbl": str})

    final["block"] = final["block"].astype("Int64")
    final["lot"] = final["lot"].astype("Int64")
    bbls = final["bbl"].dropna().unique().tolist()
    blocks = sorted(final["block"].dropna().astype(int).unique().tolist())
    bl_to_bbl = {(int(b), int(l)): bbl
                 for b, l, bbl in zip(final["block"], final["lot"], final["bbl"])
                 if pd.notna(b) and pd.notna(l)}
    # BINs (a BBL can have several) -> map each BIN to its BBL.
    bins = lpc[lpc["bbl"].isin(set(bbls))][["bbl", "bin"]].dropna()
    bins["bin"] = pd.to_numeric(bins["bin"], errors="coerce").astype("Int64").astype(str)
    bins = bins[bins["bin"] != "<NA>"]
    bin_to_bbl = dict(zip(bins["bin"], bins["bbl"]))
    return bbls, blocks, bl_to_bbl, bin_to_bbl


def _get(client, url, where, select):
    """Paginated Socrata GET with quoted/unquoted fallback on type mismatch."""
    rows, limit, offset = [], 50000, 0
    while True:
        params = {"$where": where, "$select": select, "$limit": limit, "$offset": offset}
        r = client.get(url, params=params)
        if r.status_code == 400:
            return None  # caller will try a different clause form
        r.raise_for_status()
        batch = r.json()
        rows.extend(batch)
        if len(batch) < limit:
            return rows
        offset += limit


def in_list(values, quoted):
    return ", ".join((f"'{v}'" if quoted else str(v)) for v in values)


def fetch_blocklot(client, url, ds, blocks, bl_to_bbl, select):
    pad = ds.get("block_pad")
    variants = set()
    for b in blocks:
        variants.add(str(b))
        variants.add(str(b).zfill(5))
        if pad:
            variants.add(str(b).zfill(pad))
    quoted = ds.get("block_quoted", True)
    block_vals = variants if quoted else [int(v) for v in {str(b) for b in blocks}]
    where = f"{ds['boro_clause']} AND block in ({in_list(block_vals, quoted)})"
    rows = _get(client, url, where, select)
    if rows is None:  # fallback: flip quoting
        where = f"{ds['boro_clause']} AND block in ({in_list(variants, not quoted)})"
        rows = _get(client, url, where, select) or []
    out = []
    for x in rows:
        try:
            key = (int(x["block"]), int(x["lot"]))
        except (KeyError, ValueError, TypeError):
            continue
        if key in bl_to_bbl:
            x["bbl"] = bl_to_bbl[key]
            out.append(x)
    return out


def fetch_by_key(client, url, ds, values, val_to_bbl, field, select):
    out = []
    vals = list(values)
    for i in range(0, len(vals), CHUNK):
        chunk = vals[i:i + CHUNK]
        where = f"{field} in ({in_list(chunk, quoted=True)})"
        rows = _get(client, url, where, select)
        if rows is None:  # numeric field — retry unquoted
            where = f"{field} in ({in_list(chunk, quoted=False)})"
            rows = _get(client, url, where, select) or []
        for x in rows:
            raw = str(x.get(field, "")).split(".")[0]
            x["bbl"] = val_to_bbl.get(raw, val_to_bbl.get(str(x.get(field)), raw))
            out.append(x)
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bbls, blocks, bl_to_bbl, bin_to_bbl = load_identifiers()
    print(f"Buildings: {len(bbls)} BBLs, {len(blocks)} blocks, {len(bin_to_bbl)} BINs\n")

    manifest = []
    with httpx.Client(timeout=120.0) as client:
        for ds in DATASETS:
            url = f"https://data.cityofnewyork.us/resource/{ds['id']}.json"
            select = ", ".join(dict.fromkeys(ds["fields"] + ["block", "lot"])) \
                if ds["mode"] == "blocklot" else ", ".join(ds["fields"] + [ds.get("bbl_field", ds.get("bin_field"))])
            t0 = time.monotonic()
            try:
                if ds["mode"] == "blocklot":
                    recs = fetch_blocklot(client, url, ds, blocks, bl_to_bbl, select)
                elif ds["mode"] == "bbl":
                    recs = fetch_by_key(client, url, ds, bbls,
                                        {b: b for b in bbls}, ds["bbl_field"], select)
                elif ds["mode"] == "bin":
                    recs = fetch_by_key(client, url, ds, list(bin_to_bbl),
                                        bin_to_bbl, ds["bin_field"], select)
                else:
                    continue
            except Exception as e:
                print(f"  ✗ {ds['name']:26s} ERROR {type(e).__name__}: {e}")
                manifest.append(dict(key=ds["key"], name=ds["name"], records=0, buildings=0, error=str(e)))
                continue

            df = pd.DataFrame(recs)
            n_bldg = df["bbl"].nunique() if not df.empty else 0
            df.to_csv(OUT_DIR / f"{ds['key']}.csv", index=False)
            dt = time.monotonic() - t0
            print(f"  ✓ {ds['name']:26s} {len(df):6d} records across {n_bldg:3d} buildings  ({dt:.1f}s)")
            manifest.append(dict(key=ds["key"], name=ds["name"], records=len(df), buildings=n_bldg, error=""))

    pd.DataFrame(manifest).to_csv(OUT_DIR / "_manifest.csv", index=False)
    print(f"\nWrote {OUT_DIR}/  ({len(manifest)} sources)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
