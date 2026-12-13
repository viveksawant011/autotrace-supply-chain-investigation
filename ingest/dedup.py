"""Step 22 - find exact and near-duplicate documents (Req A).

Similarity = Jaccard similarity of word 5-gram sets ("shingles").
MinHash + LSH finds candidate pairs quickly; every candidate is then verified
with the exact Jaccard. Duplicates are recorded, not deleted: a later filing that
repeats an earlier paragraph with a changed number is useful evidence.
Run from the repository root:  python ingest/dedup.py
"""
import itertools
import re
import time

from datasketch import MinHash, MinHashLSH

from db import connect

SHINGLE_WORDS = 5     # a shingle = 5 consecutive words
NUM_PERM = 128        # number of hash functions in each MinHash signature
THRESHOLD = 0.8       # Jaccard >= 0.8 -> near-duplicate


def shingles(text, k=SHINGLE_WORDS):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b)


conn = connect()
conn.execute("""CREATE TABLE IF NOT EXISTS duplicates (
    doc_id TEXT, duplicate_of TEXT, jaccard REAL, PRIMARY KEY (doc_id, duplicate_of))""")
docs = conn.execute("SELECT doc_id, source, text FROM documents ORDER BY published, doc_id").fetchall()
shingle_sets = {doc_id: shingles(text) for doc_id, _, text in docs}
source_of = {doc_id: source for doc_id, source, _ in docs}

# 1. MinHash + LSH: each document is compared only with LSH candidates (older documents).
start = time.perf_counter()
lsh = MinHashLSH(threshold=THRESHOLD, num_perm=NUM_PERM)
found = []
for doc_id, _, _ in docs:
    m = MinHash(num_perm=NUM_PERM)
    for s in shingle_sets[doc_id]:
        m.update(s.encode("utf-8"))
    for other in lsh.query(m):
        j = jaccard(shingle_sets[doc_id], shingle_sets[other])   # verify exactly
        if j >= THRESHOLD:
            found.append((doc_id, other, j))
    lsh.insert(doc_id, m)          # incremental: new documents are simply inserted
lsh_seconds = time.perf_counter() - start

# 2. Ground truth for evaluation: exact Jaccard of ALL pairs (brute force).
start = time.perf_counter()
all_j = [(a, b, jaccard(shingle_sets[a], shingle_sets[b]))
         for a, b in itertools.combinations(shingle_sets, 2)]
brute_seconds = time.perf_counter() - start
truth = {frozenset((a, b)) for a, b, j in all_j if j >= THRESHOLD}
hits = {frozenset((a, b)) for a, b, _ in found}

conn.executemany("INSERT OR REPLACE INTO duplicates VALUES (?, ?, ?)", found)
conn.commit()

print(f"documents: {len(docs)}   pairs compared by brute force: {len(all_j):,}")
print(f"pairs with Jaccard >= 0.5: {sum(j >= 0.5 for *_, j in all_j)}   >= 0.7: "
      f"{sum(j >= 0.7 for *_, j in all_j)}   >= 0.8: {len(truth)}   = 1.0 (exact): "
      f"{sum(j == 1.0 for *_, j in all_j)}")
print(f"LSH found {len(hits)} of {len(truth)} true pairs (recall "
      f"{len(hits & truth) / max(len(truth), 1):.0%}), false pairs: {len(hits - truth)}")
print(f"time: LSH {lsh_seconds:.2f} s   brute force {brute_seconds:.2f} s")

print("\nduplicate pairs by source:")
by_source = {}
for a, b, _ in found:
    key = " / ".join(sorted({source_of[a], source_of[b]}))
    by_source[key] = by_source.get(key, 0) + 1
for key, n in sorted(by_source.items()):
    print(f"   {key:<30} {n}")

print("\nexamples (newer -> older, Jaccard):")
for a, b, j in sorted(found, key=lambda x: x[2])[:8]:
    print(f"   {a}  ->  {b}   {j:.2f}")