"""
Corpus enrichment — extract per-building architectural PROSE from the two LPC
designation reports and attach it to our 116 co-ops.

This is the unstructured-text layer that lets semantic (vector) retrieval pull
ahead of keyword search: long descriptive prose ("fluted Corinthian pilasters",
"modillioned cornice") where the question's words rarely match the document's words.

Sources (public domain):
  - 1973 SoHo-Cast Iron HD report — Internet Archive OCR text (noisy but rich)
  - 2010 Extension report — born-digital, clean text

Strategy: building-DRIVEN extraction. For each building we know the exact number +
street, so we anchor on "No. <number>" in the report and fuzzy-match the following
street name (robust to OCR errors like "Ireene" for "Greene"). The 2010 (clean)
match is preferred when a building appears in both.

Run after lpc_district.py. Out: data/lpc_narratives.csv (bbl, source, text)
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
REPORTS = DATA / "lpc_reports"
NO_RE = re.compile(r"No\.\s*0*(\d+)", re.I)
NEXT_RE = re.compile(r"No\.\s*0*\d+", re.I)


ARCH_KW = ["building", "facade", "façade", "story", "stories", "iron", "brick",
           "stone", "marble", "cornice", "column", "pilaster", "style", "bay",
           "ornament", "arch", "lintel", "window", "architect", "renaissance",
           "italianate", "grec", "cast", "loft", "store", "designed", "entablature"]


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def quality_ok(block: str) -> bool:
    """Keep architectural prose; drop table-of-contents lines and citation dumps."""
    if len(block) < 160:
        return False
    if block.count(".....") or block.count(". . .") or block.count("...."):
        return False  # TOC dot leaders
    low = block.lower()
    kw = sum(1 for k in ARCH_KW if k in low)
    cites = low.count("times (") + low.count("census") + low.count("petition") + low.count("naturalization")
    return kw >= 3 and cites <= 1


def parse_street(address: str) -> tuple[int | None, str]:
    m = re.match(r"\s*(\d+)\s+(.*)", address)
    if not m:
        return None, ""
    num = int(m.group(1))
    street = re.sub(r"\s+STREET$", "", m.group(2).strip(), flags=re.I)
    return num, street.lower()


def street_match(head: str, street: str) -> bool:
    """Does the text right after 'No. N' name `street`, allowing OCR noise?"""
    head_words = re.findall(r"[A-Za-z]+", head.lower())
    st_words = street.split()
    if not head_words or not st_words:
        return False
    # compare the distinctive first word (e.g. 'greene' vs OCR 'ireene')
    if difflib.SequenceMatcher(None, head_words[0], st_words[0]).ratio() >= 0.7:
        return True
    # two-word streets like "west broadway"
    if len(st_words) > 1 and len(head_words) > 1 and head_words[0] == st_words[0]:
        return difflib.SequenceMatcher(None, head_words[1], st_words[1]).ratio() >= 0.7
    return False


def extract_1973(num: int, street: str, text: str) -> str | None:
    """1973 OCR: anchor on 'No. <num>' then fuzzy-match the street in the head."""
    best = None
    for m in NO_RE.finditer(text):
        if int(m.group(1)) != num:
            continue
        if not street_match(text[m.end(): m.end() + 30], street):
            continue
        rest = text[m.end(): m.end() + 1500]
        nxt = NEXT_RE.search(rest, 20)
        block = clean(rest[: nxt.start()] if nxt else rest[:1200])
        if quality_ok(block) and (best is None or len(block) > len(best)):
            best = block
    return best


def extract_2010(num: int, street_title: str, text: str) -> str | None:
    """2010 clean text: match the inline address (incl. ranges like '115-119 Crosby
    Street'), then take the surrounding descriptive window."""
    pat = re.compile(r"(\d+)(?:\s*[-–]\s*(\d+))?\s+" + re.escape(street_title), re.I)
    best = None
    for m in pat.finditer(text):
        lo = int(m.group(1)); hi = int(m.group(2)) if m.group(2) else lo
        if not (lo <= num <= hi):
            continue
        block = clean(text[m.start(): m.start() + 900])
        if quality_ok(block) and (best is None or len(block) > len(best)):
            best = block
    return best


def main() -> int:
    buildings = pd.read_csv(DATA / "soho_coops_final.csv", dtype={"bbl": str})
    txt_1973 = (REPORTS / "lp0768_1973.txt").read_text(errors="ignore")
    txt_2010 = (REPORTS / "lp2362_2010.txt").read_text(errors="ignore")

    rows = []
    for _, b in buildings.iterrows():
        num, street = parse_street(b["address"])
        if num is None:
            continue
        # Prefer the clean 2010 text; fall back to the 1973 OCR.
        street_title = street.title()  # "west broadway" -> "West Broadway"
        prose = extract_2010(num, street_title, txt_2010)
        source = "LPC 2010 Extension report"
        if not prose:
            prose = extract_1973(num, street, txt_1973)
            source = "LPC 1973 designation report"
        if prose:
            rows.append({"bbl": b["bbl"], "address": b["address"],
                         "source": source, "text": f"{b['address']}: {prose}"})

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "lpc_narratives.csv", index=False)
    n = len(df)
    print(f"Matched designation-report prose for {n}/{len(buildings)} buildings "
          f"({n/len(buildings):.0%} coverage)")
    print(df["source"].value_counts().to_string())
    if n:
        ex = df.iloc[0]
        print(f"\nSample — {ex['address']} ({ex['source']}):")
        print(" ", ex["text"][:400], "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
