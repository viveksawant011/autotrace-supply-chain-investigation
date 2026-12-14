"""Helpers for writing the 60-question evaluation set (data/eval/queries.csv).

  python evaluation/eval_tools.py search "renesas fire 2021"   -> top chunks (BM25 + dense) to pick gold IDs
  python evaluation/eval_tools.py show WIKI_tsmc_para13_c0       -> full text of one chunk
  python evaluation/eval_tools.py check                          -> validates queries.csv
queries.csv columns: qid, category, query, reference_answer, gold_chunks (IDs separated by ;), notes
"""
import collections
import csv
import difflib
import sqlite3
import sys

sys.path.insert(0, "retrieval")
DB = "data/autotrace.db"
QUERIES = "data/eval/queries.csv"
TARGET = {"lexical": 10, "semantic": 10, "temporal": 8, "relational": 8,
          "multi_hop": 10, "contradiction": 8, "unanswerable": 6}


def search(text):
    from bm25 import build_from_db as build_bm25
    from dense import build_from_db as build_dense
    conn = sqlite3.connect(DB)
    info = {cid: (title, chunk) for cid, title, chunk in conn.execute(
        "SELECT c.chunk_id, d.title, c.text FROM chunks c JOIN documents d ON d.doc_id = c.doc_id")}
    for name, index in [("BM25", build_bm25()), ("dense", build_dense())]:
        print(f"\n--- {name} ---")
        for cid, score in index.search(text, k=8):
            title, chunk = info[cid]
            print(f"{score:7.2f}  {cid:<42} {title[:45]}\n         {' '.join(chunk.split())[:220]}")


def show(chunk_id):
    row = sqlite3.connect(DB).execute("""SELECT d.title, d.url, d.period, c.text FROM chunks c
                                         JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id = ?""",
                                      (chunk_id,)).fetchone()
    print("not found" if not row else f"{row[0]}  (period {row[2]})\n{row[1]}\n\n{row[3]}")


def check():
    rows = list(csv.DictReader(open(QUERIES, encoding="utf-8")))
    conn = sqlite3.connect(DB)
    doc_of = dict(conn.execute("SELECT chunk_id, doc_id FROM chunks"))
    train = [r["query"].lower() for r in csv.DictReader(open("data/intent/train_pool.csv", encoding="utf-8"))]
    problems = []
    counts = collections.Counter(r["category"] for r in rows)
    for cat, n in TARGET.items():
        if counts[cat] != n:
            problems.append(f"category {cat}: {counts[cat]} questions, target {n}")
    for r in rows:
        gold = [g.strip() for g in r["gold_chunks"].split(";") if g.strip()]
        qid = r["qid"]
        if r["category"] not in TARGET:
            problems.append(f"{qid}: unknown category '{r['category']}'")
        if not r["reference_answer"].strip():
            problems.append(f"{qid}: reference answer missing")
        for g in gold:
            if g not in doc_of:
                problems.append(f"{qid}: gold chunk {g} does not exist")
        if r["category"] == "unanswerable" and gold:
            problems.append(f"{qid}: unanswerable question must have no gold chunks")
        if r["category"] != "unanswerable" and not gold:
            problems.append(f"{qid}: needs at least one gold chunk")
        if r["category"] in ("multi_hop", "contradiction") and len({doc_of.get(g) for g in gold}) < 2:
            problems.append(f"{qid}: {r['category']} needs gold chunks from >= 2 documents")
        close = max(train, key=lambda t: difflib.SequenceMatcher(None, t, r["query"].lower()).ratio())
        ratio = difflib.SequenceMatcher(None, close, r["query"].lower()).ratio()
        if ratio >= 0.8:
            problems.append(f"{qid}: too similar to an intent training query ({ratio:.2f}): '{close}'")
    print(f"{len(rows)} questions: {dict(counts)}")
    print("\n".join(problems) if problems else "OK - no problems found")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "check"
    if command == "search":
        search(" ".join(sys.argv[2:]))
    elif command == "show":
        show(sys.argv[2])
    else:
        check()