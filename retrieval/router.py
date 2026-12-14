"""Query router + Reciprocal Rank Fusion (Req B).

1. Query type -> weight per retriever.
     exact       an ID/code (e.g. 20V601000) or a "quoted phrase"  -> BM25 dominates
     relational  a company + supplier/customer words                -> entity + dense
     temporal    a year                                             -> entity (dates) + BM25 + dense
     semantic    everything else                                    -> BM25 + dense
     multi_hop / contradiction (intent model only)                  -> all retrievers
   The fine-tuned intent classifier (models/intent, D16) predicts the type. The regex rules
   (route_rules) remain as fallback and as baseline (strategy="rules").
2. rrf(): combine ranked lists.  score(d) = sum over retrievers r of  w_r / (K + rank_r(d)),  K = 60
   Only RANKS are used, so BM25 scores (0-20), cosine (0-1) and entity points need no rescaling.
Run from the repository root:  python retrieval/router.py
"""
import collections
import pathlib
import re

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from bm25 import build_from_db as build_bm25
from dense import build_from_db as build_dense
from entity import EntityRetriever, parse_query

INTENT_DIR = pathlib.Path("models/intent")
K = 60
DEPTH = 50                                   # how many results each retriever contributes
EXACT = re.compile(r'\b(?=\w*\d)(?=\w*[A-Za-z])\w{5,}\b|"[^"]+"')   # letters+digits code, or "quoted"

WEIGHTS = {
    "exact":         {"bm25": 1.0, "dense": 0.3, "entity": 0.0},
    "relational":    {"bm25": 0.5, "dense": 1.0, "entity": 2.0},
    "temporal":      {"bm25": 1.0, "dense": 1.0, "entity": 0.7},
    "semantic":      {"bm25": 1.0, "dense": 1.0, "entity": 0.0},
    "multi_hop":     {"bm25": 1.0, "dense": 1.0, "entity": 1.0},   # decomposition comes in Req D
    "contradiction": {"bm25": 1.0, "dense": 1.0, "entity": 0.5},   # retrieve broadly; NLI checks later
}


def route_rules(query):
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


class IntentClassifier:
    """The fine-tuned MiniLM from training/intent_train.py (D16)."""
    def __init__(self, path=INTENT_DIR):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def predict(self, query):
        """Return (intent, probability)."""
        with torch.no_grad():
            probs = self.model(**self.tokenizer(query, return_tensors="pt")).logits.softmax(dim=-1)[0]
        best = int(probs.argmax())
        return self.model.config.id2label[best], float(probs[best])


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
        self.intent = IntentClassifier() if INTENT_DIR.exists() else None

    def search(self, query, k=10, strategy="auto"):
        """strategy: 'auto' (intent model), 'rules' (regex router), 'hybrid' (BM25 + dense, equal
        weights), or one retriever name."""
        if strategy == "auto" and self.intent:
            qtype = self.intent.predict(query)[0]
            weights = WEIGHTS[qtype]
        elif strategy in ("auto", "rules"):
            qtype, weights = route_rules(query)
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
                  "airbag recall", "chip crisis hits carmakers",
                  "Which carmakers could be hit if Aptiv runs short of chips?",
                  "Do BMW's reports and Wikipedia disagree about 2021 production?"]:
        qtype, results = router.search(query, k=5)
        intent, prob = router.intent.predict(query) if router.intent else ("-", 0.0)
        print(f"\nquery: {query}\n   intent model: {intent} ({prob:.2f})   rules: {route_rules(query)[0]}")
        for cid, score, src in results:
            print(f"   {score:.4f}  {cid:<38} {', '.join(src):<28} {title_of[cid][:45]}")