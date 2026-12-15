"""Evaluate AutoTrace on the 60 frozen questions (data/eval/queries.csv).

1. Retrieval (54 answerable questions): Recall@5, Recall@10, MRR@10, nDCG@10 against the gold chunks,
   for each retriever alone, the simple hybrid baseline, the router, and the full system
   (router + multi-hop decomposition).
2. Answers, full system and three ablations (no router, no decomposition, no verifier):
     answered rate and abstention accuracy, best-fact token F1 and reference recall vs the reference
     answer, citation hit (a cited fact comes from a gold chunk), false "genuine conflict" on the
     8 contradiction questions (all are period/entity/scope differences), time per stage.
Per-question results -> report/evidence/eval_per_question.csv (for the failure analysis).
Run from the repository root:  python evaluation/run_eval.py
"""
import collections
import csv
import math
import statistics
import sys

sys.path.insert(0, "retrieval")
sys.path.insert(0, "reasoning")
from bm25 import tokenize                       # noqa: E402  (stemmed, no stop words)
from pipeline import AutoTrace                  # noqa: E402

K = 10
rows = list(csv.DictReader(open("data/eval/queries.csv", encoding="utf-8")))
gold = {r["qid"]: {g.strip() for g in r["gold_chunks"].split(";") if g.strip()} for r in rows}
answerable = [r for r in rows if r["category"] != "unanswerable"]


def retrieval_metrics(ranked, gold_set):
    top = ranked[:K]
    r5 = len(set(ranked[:5]) & gold_set) / len(gold_set)
    r10 = len(set(top) & gold_set) / len(gold_set)
    mrr = next((1 / (i + 1) for i, c in enumerate(top) if c in gold_set), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(top) if c in gold_set)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold_set), K)))
    return r5, r10, mrr, dcg / idcg


def token_f1(pred, ref):
    p, r = collections.Counter(tokenize(pred)), collections.Counter(tokenize(ref))
    common = sum((p & r).values())
    if not common:
        return 0.0
    precision, recall = common / sum(p.values()), common / sum(r.values())
    return 2 * precision * recall / (precision + recall)


system = AutoTrace()
router = system.router

# ---------------- 1. retrieval ----------------
strategies = ["bm25", "dense", "entity", "hybrid", "auto"]
scores = {s: [] for s in strategies + ["system"]}
by_cat = collections.defaultdict(lambda: collections.defaultdict(list))
full_results = {}
for r in rows:
    full_results[r["qid"]] = system.answer(r["query"])          # full system, reused in part 2
for r in answerable:
    for s in strategies:
        ranked = [cid for cid, _, _ in router.search(r["query"], k=K, strategy=s)[1]]
        m = retrieval_metrics(ranked, gold[r["qid"]])
        scores[s].append(m)
        by_cat[s][r["category"]].append(m[1])
    m = retrieval_metrics(full_results[r["qid"]]["chunks"], gold[r["qid"]])
    scores["system"].append(m)
    by_cat["system"][r["category"]].append(m[1])

print(f"RETRIEVAL ({len(answerable)} answerable questions)")
print(f"{'strategy':<10}{'R@5':>7}{'R@10':>7}{'MRR':>7}{'nDCG@10':>9}")
for s, ms in scores.items():
    print(f"{s:<10}" + "".join(f"{statistics.mean(x[i] for x in ms):>{w}.3f}"
                                for i, w in [(0, 7), (1, 7), (2, 7), (3, 9)]))
cats = sorted({r["category"] for r in answerable})
print("\nRecall@10 per category:")
print(f"{'strategy':<10}" + "".join(f"{c[:12]:>14}" for c in cats))
for s in ["bm25", "dense", "hybrid", "auto", "system"]:
    print(f"{s:<10}" + "".join(f"{statistics.mean(by_cat[s][c]):>14.3f}" for c in cats))

# ---------------- 2. answers + ablations ----------------
configs = {"full": {}, "no_router": {"strategy": "hybrid"},
           "no_decomposition": {"decompose": False}, "no_verifier": {"verify": False},
           "hybrid_focus": {"strategy": "hybrid", "focus": True}}          # D27, added after the evaluation
per_question = []
print(f"\nANSWERS ({len(rows)} questions)")
print(f"{'config':<18}{'answered':>9}{'abstain ok':>11}{'best F1':>9}{'ref recall':>11}{'cite hit':>9}"
      f"{'false genuine':>14}{'sec/q':>7}")
for name, kwargs in configs.items():
    recs = []
    for r in rows:
        res = full_results[r["qid"]] if name == "full" else system.answer(r["query"], **kwargs)
        facts = res["verified"]
        fact_tokens = set(t for f in facts for t in tokenize(f["text"]))
        ref_tokens = set(tokenize(r["reference_answer"]))
        rec = {"config": name, "qid": r["qid"], "category": r["category"], "intent": res["intent"],
               "abstain": res["abstain"], "n_facts": len(facts),
               "best_f1": 0.0 if res["abstain"] else max((token_f1(f["text"], r["reference_answer"]) for f in facts),
                                                          default=0.0),
               "ref_recall": 0.0 if res["abstain"] else len(fact_tokens & ref_tokens) / max(len(ref_tokens), 1),
               # an abstention shows no answer, so it cannot earn a citation hit (fixed after D25, see D26)
               "cite_hit": not res["abstain"] and any(f["chunk_id"] in gold[r["qid"]] for f in facts),
               "genuine_conflict": any(c["reason"] == "genuine" for c in res["sections"]["conflicting"]),
               "seconds": sum(res["timing"].values())}
        recs.append(rec)
    per_question += recs
    ans = [x for x in recs if x["category"] != "unanswerable"]
    text_q = [x for x in ans if x["category"] != "contradiction"]          # F1 only where a factual answer exists
    una = [x for x in recs if x["category"] == "unanswerable"]
    con = [x for x in recs if x["category"] == "contradiction"]
    print(f"{name:<18}{sum(not x['abstain'] for x in ans) / len(ans):>9.3f}"
          f"{sum(x['abstain'] for x in una) / max(len(una), 1):>11.3f}"
          f"{statistics.mean(x['best_f1'] for x in text_q):>9.3f}"
          f"{statistics.mean(x['ref_recall'] for x in text_q):>11.3f}"
          f"{sum(x['cite_hit'] for x in ans) / len(ans):>9.3f}"
          f"{sum(x['genuine_conflict'] for x in con) / max(len(con), 1):>14.3f}"
          f"{statistics.mean(x['seconds'] for x in recs):>7.2f}")

full = [x for x in per_question if x["config"] == "full"]
print("\nfull system per category (cite hit / best F1 / answered):")
for c in sorted({x["category"] for x in full}):
    xs = [x for x in full if x["category"] == c]
    print(f"   {c:<14} {sum(x['cite_hit'] for x in xs) / len(xs):.2f} / "
          f"{statistics.mean(x['best_f1'] for x in xs):.2f} / {sum(not x['abstain'] for x in xs)}/{len(xs)}")
stage = collections.defaultdict(list)
for res in full_results.values():
    for k_, v in res["timing"].items():
        stage[k_].append(v)
print("mean time per stage (full):", {k_: round(statistics.mean(v), 2) for k_, v in stage.items()})

# intent model on the REAL evaluation questions (its own test set used template wording, D16)
EXPECTED = {"lexical": "exact", "semantic": "semantic", "temporal": "temporal", "relational": "relational",
            "multi_hop": "multi_hop", "contradiction": "contradiction"}
pairs = [(EXPECTED[x["category"]], x["intent"]) for x in full if x["category"] in EXPECTED]
print(f"\nintent accuracy on the {len(pairs)} answerable evaluation questions: "
      f"{sum(a == b for a, b in pairs) / len(pairs):.3f}")
for cat in sorted(set(EXPECTED.values())):
    got = collections.Counter(b for a, b in pairs if a == cat)
    print(f"   {cat:<14} -> {dict(got)}")

with open("report/evidence/eval_per_question.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=per_question[0].keys())
    writer.writeheader()
    writer.writerows(per_question)
print("per-question results -> report/evidence/eval_per_question.csv")