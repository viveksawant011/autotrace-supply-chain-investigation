"""Query router + Reciprocal Rank Fusion (Req B).

1. route(): rules decide the query type and how much each retriever is trusted.
     exact       an ID/code (e.g. 20V601000) or a "quoted phrase"  -> BM25 dominates
     relational  a company + supplier/customer words                -> entity + dense
     temporal    a year                                             -> entity (dates) + BM25 + dense
     semantic    everything else                                    -> BM25 + dense
   (The fine-tuned intent classifier, Req C, will replace these rules later.)
2. rrf(): combine ranked lists.  score(d) = sum over retrievers r of  w_r / (K + rank_r(d)),  K = 60
   Only RANKS are used, so BM25 scores (0-20), cosine (0-1) and entity points need no rescaling.
Run from the repository root:  python retrieval/router.py
"""
import collections
import re

from bm25 import build_from_db as build_bm25
from dense import build_from_db as build_dense
from entity import EntityRetriever, parse_query

K = 60
DEPTH = 50                                   # how many results each retriever contributes
EXACT = re.compile(r'\b(?=\w*\d)(?=\w*[A-Za-z])\w{5,}\b|"[^"]+"')   # letters+digits code, or "quoted"

WEIGHTS = {
    "exact":      {"bm25": 1.0, "dense": 0.3, "entity": 0.0},
    "relational": {"bm25": 0.5, "dense": 1.0, "entity": 2.0},
    "temporal":   {"bm25": 1.0, "dense": 1.0, "entity": 0.7},
    "semantic":   {"bm25": 1.0, "dense": 1.0, "entity": 0.0},
}


def route(query):
    companies, years, relational = parse_query(query)
    if EXACT.search(query):
        qtype = "exact"
    elif companies and relational:
        qtype = "relational"
    elif years:
        qtype = "temporal"
    else:
        qtype = "semantic"
    return qtype, WEIGHTS[qtype]


def rrf(ranked_lists, weights):
    """ranked_lists: {retriever: [chunk_id, ...] best first}. Returns [(chunk_id, score, sources)]."""
    scores, sources = collections.defaultdict(float), collections.defaultdict(list)
    for name, ids in ranked_lists.items():
        for rank, cid in enumerate(ids, start=1):
            if weights.get(name, 0) > 0:
                scores[cid] += weights[name] / (K + rank)
                sources[cid].append(f"{name}#{rank}")
    return [(cid, s, sources[cid]) for cid, s in sorted(scores.items(), key=lambda x: -x[1])]


class Router:
    def __init__(self):
        self.retrievers = {"bm25": build_bm25(), "dense": build_dense(), "entity": EntityRetriever()}

    def search(self, query, k=10, strategy="auto"):
        """strategy: 'auto' (router), 'hybrid' (BM25 + dense, equal weights), or one retriever name."""
        if strategy == "auto":
            qtype, weights = route(query)
        elif strategy == "hybrid":
            qtype, weights = "hybrid", {"bm25": 1.0, "dense": 1.0}
        else:
            qtype, weights = strategy, {strategy: 1.0}
        ranked = {name: [cid for cid, _ in r.search(query, DEPTH)]
                  for name, r in self.retrievers.items() if weights.get(name, 0) > 0}
        return qtype, rrf(ranked, weights)[:k]


if __name__ == "__main__":
    import sqlite3
    router = Router()
    title_of = dict(sqlite3.connect("data/autotrace.db").execute(
        "SELECT c.chunk_id, d.title FROM chunks c JOIN documents d ON d.doc_id = c.doc_id"))
    for query in ["20V601000", "Which suppliers serve BMW?", "What happened to Renesas in 2021?",
                  "airbag recall", "chip crisis hits carmakers"]:
        qtype, results = router.search(query, k=5)
        print(f"\nquery: {query}   ->  type: {qtype}  weights: {WEIGHTS[qtype]}")
        for cid, score, src in results:
            print(f"   {score:.4f}  {cid:<38} {', '.join(src):<28} {title_of[cid][:45]}")