"""Step 1 - audit the NHTSA recall source before building the pipeline.

Checks: (1) catalogue <-> files integrity, (2) which text fields are filled,
(3) text-length statistics, (4) how much of the corpus touches our scope.
Run from the repository root:  python ingest/audit_nhtsa.py
"""
import json
import re
import pathlib

import pandas as pd

RAW = pathlib.Path("data/raw/nhtsa")
CATALOGUE = pathlib.Path("data/metadata/nhtsa_catalogue.csv")

# The free-text fields of an NHTSA recall record: this is the NLP payload.
TEXT_FIELDS = ["Summary", "Consequence", "Remedy", "Notes"]

# Regex patterns for the themes in our project scope (case-insensitive).
SCOPE_TERMS = {
    "semiconductor": r"\b(semiconductor|chip|microcontroller|integrated circuit)s?\b",
    "battery": r"\b(batter(y|ies)|high[- ]voltage|traction)\b",
    "software": r"\b(software|firmware|over[- ]the[- ]air|OTA)\b",
    "supplier": r"\b(supplier|manufactured by|produced by)\b",
}

cat = pd.read_csv(CATALOGUE)
on_disk = {p.name for p in RAW.glob("*.json")}
listed = set(cat["filename"])

print("== 1. Integrity ==")
print("catalogue rows:", len(cat), "| JSON files on disk:", len(on_disk))
print("in catalogue but missing on disk:", sorted(listed - on_disk))
print("on disk but NOT in catalogue:", sorted(on_disk - listed))
print("duplicate campaign IDs:", int(cat["campaign"].duplicated().sum()))

rows = []
first_keys = None
for fn in sorted(listed & on_disk):
    rec = json.loads((RAW / fn).read_text(encoding="utf-8"))
    first_keys = first_keys or list(rec.keys())
    text = " ".join(str(rec.get(f) or "") for f in TEXT_FIELDS)
    row = {"filename": fn, "n_words": len(text.split())}
    for f in TEXT_FIELDS:
        row[f"has_{f}"] = bool(str(rec.get(f) or "").strip())
    for theme, pattern in SCOPE_TERMS.items():
        row[theme] = bool(re.search(pattern, text, flags=re.IGNORECASE))
    rows.append(row)
df = pd.DataFrame(rows)

print("\n== 2. Field completeness (% of records with a non-empty field) ==")
print((df[[f"has_{f}" for f in TEXT_FIELDS]].mean() * 100).round(1).to_string())

print("\n== 3. Words per record (all text fields joined) ==")
print(df["n_words"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(1).to_string())
print("records > 128 words:", int((df.n_words > 128).sum()),
      "| > 256:", int((df.n_words > 256).sum()),
      "| > 512:", int((df.n_words > 512).sum()))

print("\n== 4. Scope coverage (number of records mentioning each theme) ==")
print(df[list(SCOPE_TERMS)].sum().to_string())

print("\n== 5. Keys of one raw record ==")
print(first_keys)