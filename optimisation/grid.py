"""Resource-constrained optimisation experiments (Req G). Quality AND latency for each setting.

  python optimisation/grid.py chunks    chunk size 128/256/512 words x embedding model (MiniLM vs bge-small)
  python optimisation/grid.py depth     retrieval depth: document recall at k = 3/5/10/20
  python optimisation/grid.py context   context length: chunks passed to the answer stage (1/3/5/8/10)
  python optimisation/grid.py ann       exact (flat) vs approximate (HNSW) search: real index + 100k synthetic
Quality is measured at DOCUMENT level (a hit = a chunk from a gold document), so different chunk sizes are
comparable with the gold set (whose chunk IDs come from 128-word chunking). 54 answerable questions.
"""
import csv
import sqlite3
import statistics
import sys
import time

import torch  # noqa: F401  -- load PyTorch's OpenMP before faiss (avoids a macOS segfault)
import faiss
import numpy as np

sys.path.insert(0, "retrieval")
sys.path.insert(0, "ingest")
from bm25 import BM25                           # noqa: E402
from db import chunk_text                       # noqa: E402
from dense import DenseIndex                    # noqa: E402
from router import rrf                          # noqa: E402

MODELS = {"MiniLM": "sentence-transformers/all-MiniLM-L6-v2", "bge-small": "BAAI/bge-small-en-v1.5"}
BGE_QUERY = "Represent this sentence for searching relevant passages: "     # bge's recommended query prefix

conn = sqlite3.connect("data/autotrace.db")
doc_of_chunk = dict(conn.execute("SELECT chunk_id, doc_id FROM chunks"))
documents = conn.execute("SELECT doc_id, text FROM documents").fetchall()
questions = [r for r in csv.DictReader(open("data/eval/queries.csv", encoding="utf-8")) if r["category"] != "unanswerable"]
gold_docs = {r["qid"]: {doc_of_chunk[g.strip()] for g in r["gold_chunks"].split(";") if g.strip()} for r in questions}


def doc_ranking(chunk_ids, doc_of):
    ranked = []
    for c in chunk_ids:
        if doc_of[c] not in ranked:
            ranked.append(doc_of[c])
    return ranked


def doc_metrics(ranked_docs, gold, ks=(5, 10)):
    out = {f"R@{k}": len(set(ranked_docs[:k]) & gold) / len(gold) for k in ks}
    out["MRR"] = next((1 / (i + 1) for i, d in enumerate(ranked_docs[:10]) if d in gold), 0.0)
    return out


def chunk_corpus(size):
    ids, texts, doc_of = [], [], {}
    for doc_id, text in documents:
        for i, piece in enumerate(chunk_text(text, size=size, overlap=size // 4)):
            cid = f"{doc_id}_s{size}_c{i}"
            ids.append(cid)
            texts.append(piece)
            doc_of[cid] = doc_id
    return ids, texts, doc_of


def experiment_chunks():
    print(f"{'size':>5} {'model':<10}{'chunks':>7}{'trunc%':>8}{'enc s':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}"
          f"{'ms/query':>10}   (hybrid = BM25 + dense, RRF)")
    for size in (128, 256, 512):
        ids, texts, doc_of = chunk_corpus(size)
        bm25 = BM25()
        for cid, t in zip(ids, texts):
            bm25.add(cid, t)
        for name, model_name in MODELS.items():
            dense = DenseIndex(model_name)
            limit = dense.model.max_seq_length
            truncated = sum(len(dense.model.tokenizer(t)["input_ids"]) > limit for t in texts) / len(texts)
            start = time.perf_counter()
            dense.add(ids, texts)
            encode_s = time.perf_counter() - start
            metrics, times = [], []
            for q in questions:
                start = time.perf_counter()
                d = [c for c, _ in dense.search((BGE_QUERY if "bge" in name else "") + q["query"], 50)]
                b = [c for c, _ in bm25.search(q["query"], 50)]
                fused = [c for c, _, _ in rrf({"bm25": b, "dense": d}, {"bm25": 1.0, "dense": 1.0})]
                times.append(time.perf_counter() - start)
                metrics.append(doc_metrics(doc_ranking(fused, doc_of), gold_docs[q["qid"]]))
            print(f"{size:>5} {name:<10}{len(ids):>7}{truncated * 100:>7.1f}%{encode_s:>7.1f}"
                  + "".join(f"{statistics.mean(m[k] for m in metrics):>7.3f}" for k in ("R@5", "R@10", "MRR"))
                  + f"{statistics.mean(times) * 1000:>10.1f}")


def experiment_depth():
    from router import Router
    router = Router()
    ks = (3, 5, 10, 20)
    rec = {k: [] for k in ks}
    for q in questions:
        ranked = doc_ranking([c for c, _, _ in router.search(q["query"], k=40, strategy="hybrid")[1]], doc_of_chunk)
        for k in ks:
            rec[k].append(len(set(ranked[:k]) & gold_docs[q["qid"]]) / len(gold_docs[q["qid"]]))
    print("hybrid retrieval, document recall by depth k:")
    for k in ks:
        print(f"   k={k:<3} R@k {statistics.mean(rec[k]):.3f}")


def experiment_context():
    sys.path.insert(0, "reasoning")
    from bm25 import tokenize
    from pipeline import AutoTrace
    system = AutoTrace()
    allq = list(csv.DictReader(open("data/eval/queries.csv", encoding="utf-8")))
    gold = {r["qid"]: {g.strip() for g in r["gold_chunks"].split(";") if g.strip()} for r in allq}
    print(f"{'chunks':>7}{'answered':>10}{'abstain ok':>11}{'ref recall':>11}{'cite hit':>9}{'evidence s':>11}"
          f"{'verify s':>9}{'total s':>8}")
    for k in (1, 3, 5, 8, 10):
        res = [(r, system.answer(r["query"], k=k)) for r in allq]
        ans = [(r, x) for r, x in res if r["category"] != "unanswerable"]
        una = [x for r, x in res if r["category"] == "unanswerable"]
        text = [(r, x) for r, x in ans if r["category"] != "contradiction"]
        ref_recall = statistics.mean(
            0.0 if x["abstain"] else len({t for f in x["verified"] for t in tokenize(f["text"])} &
                                         set(tokenize(r["reference_answer"]))) / max(len(set(tokenize(r["reference_answer"]))), 1)
            for r, x in text)
        print(f"{k:>7}{sum(not x['abstain'] for _, x in ans) / len(ans):>10.3f}"
              f"{sum(x['abstain'] for x in una) / len(una):>11.3f}{ref_recall:>11.3f}"
              f"{sum(not x['abstain'] and any(f['chunk_id'] in gold[r['qid']] for f in x['verified']) for r, x in ans) / len(ans):>9.3f}"
              + "".join(f"{statistics.mean(x['timing'][s] for _, x in res):>{w}.2f}" for s, w in
                        (("evidence", 11), ("verification", 9)))
              + f"{statistics.mean(sum(x['timing'].values()) for _, x in res):>8.2f}")


def experiment_ann():
    dense = DenseIndex()
    rows = conn.execute("SELECT chunk_id, text FROM chunks").fetchall()
    real = dense.encode([t for _, t in rows])
    queries = dense.encode([q["query"] for q in questions])
    rng = np.random.default_rng(42)
    synthetic = real[rng.integers(0, len(real), 100_000)] + rng.normal(0, 0.05, (100_000, real.shape[1])).astype("float32")
    synthetic /= np.linalg.norm(synthetic, axis=1, keepdims=True)          # 100k realistic, clustered vectors
    print(f"{'index':<8}{'vectors':>9}{'build s':>9}{'ms/query':>10}{'recall@10 vs exact':>20}")
    for label, data in (("real", real), ("synth", synthetic)):
        flat = faiss.IndexFlatIP(data.shape[1])
        hnsw = faiss.IndexHNSWFlat(data.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efSearch = 64
        results = {}
        for name, index in (("flat", flat), ("HNSW", hnsw)):
            start = time.perf_counter()
            index.add(data)
            build = time.perf_counter() - start
            start = time.perf_counter()
            found = [index.search(q[None, :], 10)[1][0] for q in queries]      # one query at a time, like the app
            ms = (time.perf_counter() - start) * 1000 / len(queries)
            results[name] = found
            agree = statistics.mean(len(set(a) & set(b)) / 10 for a, b in zip(found, results["flat"]))
            print(f"{label + ' ' + name:<14}{index.ntotal:>9}{build:>9.2f}{ms:>10.3f}{agree:>20.3f}")


if __name__ == "__main__":
    {"chunks": experiment_chunks, "depth": experiment_depth,
     "context": experiment_context, "ann": experiment_ann}[sys.argv[1] if len(sys.argv) > 1 else "chunks"]()