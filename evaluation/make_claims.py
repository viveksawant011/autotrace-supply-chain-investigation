"""Claim set for evaluating the verifier on its own (Req F).

Every claim cites one chunk; its label follows from how it was made:
  verbatim         first ~75 % of a real sentence of the cited chunk      -> supported
  number_changed   the sentence with one number altered                   -> unsupported
  entity_swapped   the sentence with one company replaced by another      -> unsupported
  wrong_citation   the sentence, but cited to a SIMILAR chunk of another document -> unsupported
Each claim gets a split: dev (to choose the verifier's threshold) or test (to report results).
Run from the repository root:  python eval/make_claims.py
"""
import csv
import pathlib
import random
import re
import sqlite3
import sys
import zlib

sys.path.insert(0, "retrieval")
from dense import build_from_db                 # noqa: E402

OUT = pathlib.Path("data/claims/claims.csv")
PER_TYPE = 20
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
OEMS = ["BMW", "Volkswagen", "Mercedes-Benz", "Audi", "Porsche", "Ford", "General Motors", "Stellantis"]
SUPPLIERS = ["Aptiv", "Visteon", "BorgWarner", "Lear", "Continental", "Bosch", "NXP", "Renesas", "TSMC"]
random.seed(42)

conn = sqlite3.connect("data/autotrace.db")
doc_of = dict(conn.execute("SELECT chunk_id, doc_id FROM chunks"))
text_of = dict(conn.execute("SELECT chunk_id, text FROM chunks"))
# candidate sentences: 12-50 words, contain a number
cands = []
for chunk_id, text in conn.execute("SELECT chunk_id, text FROM chunks"):
    for s in SPLIT.split(text):
        if 12 <= len(s.split()) <= 50 and NUMBER.search(s):
            cands.append((chunk_id, s.strip()))
random.shuffle(cands)
print(f"candidate sentences with a number: {len(cands)}")


def change_number(s):
    m = NUMBER.search(s)
    old = m.group()
    digits = old.replace(",", "")
    new = str(round(float(digits) * 2 + 7)) if "." not in digits else f"{float(digits) * 2 + 0.7:.1f}"
    return s[:m.start()] + new + s[m.end():]


def swap_entity(s):
    for name in OEMS + SUPPLIERS:
        if re.search(rf"\b{re.escape(name)}\b", s):
            pool = OEMS if name in OEMS else SUPPLIERS
            other = random.choice([x for x in pool if x != name and x not in s])
            return re.sub(rf"\b{re.escape(name)}\b", other, s, count=1)
    return None


dense = build_from_db()
rows, used = [], set()


def add(kind, claim, chunk_id, label, source_chunk):
    rows.append({"claim_id": f"C{len(rows) + 1:03d}", "type": kind, "claim": claim, "cited_chunk": chunk_id,
                 "label": label, "split": "dev" if zlib.crc32(source_chunk.encode()) % 2 == 0 else "test"})   # stable


for kind in ["verbatim", "number_changed", "entity_swapped", "wrong_citation"]:
    n = 0
    for chunk_id, s in cands:
        if n == PER_TYPE:
            break
        if s in used:
            continue
        if kind == "verbatim":                      # a complete sentence of the cited chunk, as our system cites it
            claim, cited, label = s, chunk_id, "supported"
        elif kind == "number_changed":
            claim, cited, label = change_number(s), chunk_id, "unsupported"
        elif kind == "entity_swapped":
            claim = swap_entity(s)
            if not claim:
                continue
            cited, label = chunk_id, "unsupported"
        else:   # wrong_citation: most similar chunk from a different document that does not contain s
            cited = next((c for c, _ in dense.search(s, k=10)
                          if doc_of[c] != doc_of[chunk_id] and s not in text_of[c]), None)   # FY copies!
            if not cited:
                continue
            claim, label = s, "unsupported"
        used.add(s)
        add(kind, claim, cited, label, chunk_id)
        n += 1

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
counts = {}
for r in rows:
    counts[(r["type"], r["split"])] = counts.get((r["type"], r["split"]), 0) + 1
print(f"{len(rows)} claims -> {OUT}")
for key, n in sorted(counts.items()):
    print(f"   {key[0]:<16}{key[1]:<6}{n}")
for r in rows[::max(1, len(rows) // 6)]:
    print(f"   [{r['type']}] {r['claim'][:100]}  -> {r['cited_chunk']} ({r['label']})")