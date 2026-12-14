"""Candidate sentence pairs for the NLI / contradiction evaluation set (Req C, E).

Two kinds of REAL pairs from the corpus, for you to label by hand:
  year_change   the same company says almost the same sentence in its FY2021 and FY2022 10-K,
                but some words/numbers changed  -> often a "period" difference, not a contradiction
  cross_source  two sentences from DIFFERENT sources (e.g. Wikipedia vs a report) with very
                similar meaning (MiniLM cosine >= 0.7) -> agree, differ, or conflict?
Output: data/nli/candidates.csv with empty columns `label` and `reason` to fill in.
Run from the repository root:  python evaluation/make_nli_candidates.py
"""
import collections
import csv
import difflib
import pathlib
import random
import re
import sqlite3

import numpy as np
from sentence_transformers import SentenceTransformer

OUT = pathlib.Path("data/nli/candidates.csv")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")          # sentence end followed by a capital letter
N_PER_KIND = 25
random.seed(42)

# 1. Sentences (12-60 words) from whole documents, with their source, company and period.
sentences = []
for doc_id, source, company, period, text in sqlite3.connect("data/autotrace.db").execute(
        "SELECT doc_id, source, company, period, text FROM documents"):
    for s in SPLIT.split(text):
        if 12 <= len(s.split()) <= 60:
            sentences.append({"id": doc_id, "source": source, "company": company, "period": period, "text": s.strip()})
print(f"sentences: {len(sentences)}")

# 2. year_change: FY2022 sentence with a number vs the most similar FY2021 sentence of the same company.
by_company_year = collections.defaultdict(list)
for s in sentences:
    if s["source"] == "sec_10k":
        by_company_year[(s["company"], s["period"])].append(s)
year_pairs = []
for (company, period), items in by_company_year.items():
    if period != "2022":
        continue
    for new in items:
        if not re.search(r"\d", new["text"]):
            continue
        best, best_ratio = None, 0.0
        for old in by_company_year.get((company, "2021"), []):
            matcher = difflib.SequenceMatcher(None, old["text"], new["text"])
            if matcher.quick_ratio() > best_ratio and matcher.ratio() > best_ratio:   # quick upper bound first
                best, best_ratio = old, matcher.ratio()
        if best and 0.6 <= best_ratio < 0.98:                 # similar, but NOT identical
            year_pairs.append(("year_change", best, new, best_ratio))

# 3. cross_source: most similar sentence from a different source (cosine on MiniLM embeddings).
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
emb = model.encode([s["text"] for s in sentences], normalize_embeddings=True, batch_size=64)
sim = emb @ emb.T                                              # cosine similarity of every pair
cross_pairs, seen = [], set()
for i, s in enumerate(sentences):
    for j in np.argsort(-sim[i])[:20]:
        t = sentences[j]
        if t["source"] != s["source"] and sim[i, j] >= 0.7 and frozenset((i, j)) not in seen:
            seen.add(frozenset((i, j)))
            cross_pairs.append(("cross_source", s, t, float(sim[i, j])))
            break

print(f"candidates found: year_change {len(year_pairs)}, cross_source {len(cross_pairs)}")
chosen = (random.sample(year_pairs, min(N_PER_KIND, len(year_pairs)))
          + random.sample(cross_pairs, min(N_PER_KIND, len(cross_pairs))))

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["pair_id", "kind", "similarity", "premise_id", "premise", "hypothesis_id",
                     "hypothesis", "label", "reason"])
    for n, (kind, a, b, score) in enumerate(chosen, start=1):
        writer.writerow([f"P{n:02d}", kind, round(score, 2), a["id"], a["text"], b["id"], b["text"], "", ""])
print(f"{len(chosen)} pairs -> {OUT}  (fill in 'label' and 'reason')")
