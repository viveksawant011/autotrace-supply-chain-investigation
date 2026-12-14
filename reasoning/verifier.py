"""Verifier: is each claim supported by its cited evidence? Answer or abstain? (Req F)

Three independent checks per claim (not an LLM grading itself):
  1. NLI entailment   P(entailment), premise = cited chunk, hypothesis = claim (model from D18)
  2. number match     every number in the claim also appears in the cited chunk
  3. entity match     every company in the claim appears in the chunk (text or its document's company)
  support score = P(entailment) if checks 2 and 3 pass, otherwise 0
Answer level: coverage = share of asked companies / years / multi-hop sub-questions that have
verified support. Abstain if no claim is verified or coverage < 0.5.
Evaluation on data/claims/claims.csv: threshold chosen on DEV (best F1), results reported on TEST.
Run from the repository root:  python reasoning/verifier.py
"""
import csv
import re
import sqlite3
import sys

sys.path.insert(0, "retrieval")
from bm25 import tokenize                       # noqa: E402
from entity import parse_query                  # noqa: E402  (also puts ingest/ on the path)
from nli import NLI                             # noqa: E402
from relations import canonical_of              # noqa: E402

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MIN_COVERAGE = 0.5
# question words that say nothing about the topic (stemmed like BM25)
GENERIC = set(tokenize("how much many what which when who why did do does percentage share total number "
                       "year fiscal company companies during happen happened"))

def numbers(text):
    return {n.replace(",", "") for n in NUMBER.findall(text)}


class Verifier:
    def __init__(self, nli=None, path="data/autotrace.db"):
        self.nli = nli or NLI()
        self.conn = sqlite3.connect(path)

    def evidence(self, chunk_id):
        text, company = self.conn.execute("""SELECT c.text, d.company FROM chunks c
                                             JOIN documents d ON d.doc_id = c.doc_id
                                             WHERE c.chunk_id = ?""", (chunk_id,)).fetchone()
        return text, canonical_of(company)

    def check(self, claims):
        """claims: [(claim_text, cited_chunk_id)] -> one result dict per claim."""
        results = []
        for claim, chunk_id in claims:
            text, company = self.evidence(chunk_id)
            # NLI was trained on short premises: test the claim against the whole chunk AND each
            # of its sentences, keep the best entailment (supported if ANY sentence entails it)
            premises = [text] + [s for s in SPLIT.split(text) if len(s.split()) >= 5]
            entail = max(probs["entailment"] for _, probs in self.nli.predict([(p, claim) for p in premises]))
            numbers_ok = numbers(claim) <= numbers(text)                       # subset
            entities_ok = parse_query(claim)[0] <= (parse_query(text)[0] | ({company} if company else set()))
            results.append({"entailment": entail, "numbers_ok": numbers_ok, "entities_ok": entities_ok,
                            "score": entail if numbers_ok and entities_ok else 0.0})
        return results


def coverage(query, verified, plan=None):
    """Share of asked companies, years and multi-hop sub-questions with verified support.
    verified: list of {'text', 'company', 'period'} of claims that passed the verifier."""
    companies, years, _ = parse_query(query)
    checks = [any(c in parse_query(v["text"])[0] or v.get("company") == c for v in verified) for c in companies]
    checks += [any(str(y) in v["text"] or v.get("period") == str(y) for v in verified) for y in years]
    if plan:
        checks += [bool(h["found"]) for h in plan["hops"][1:]]
    # post-hoc fix 3 (after D23): the question's topic terms must appear in the verified facts
    # (catches companies outside the gazetteer, e.g. Honda, and asked attributes, e.g. "aerospace")
    terms = set(tokenize(query)) - GENERIC - {str(y) for y in years}
    if terms:
        fact_terms = {t for v in verified for t in tokenize(v["text"])}
        checks.append(len(terms & fact_terms) / len(terms))
    return sum(checks) / len(checks) if checks else 1.0


def should_abstain(n_verified, cov):
    return n_verified == 0 or cov < MIN_COVERAGE


def prf(pred_unsupported, gold_unsupported):
    tp = sum(p and g for p, g in zip(pred_unsupported, gold_unsupported))
    prec = tp / max(sum(pred_unsupported), 1)
    rec = tp / max(sum(gold_unsupported), 1)
    acc = sum(p == g for p, g in zip(pred_unsupported, gold_unsupported)) / len(gold_unsupported)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9), acc


if __name__ == "__main__":
    rows = list(csv.DictReader(open("data/claims/claims.csv", encoding="utf-8")))
    results = Verifier().check([(r["claim"], r["cited_chunk"]) for r in rows])
    gold = [r["label"] == "unsupported" for r in rows]           # positive class = unsupported claim
    dev = [i for i, r in enumerate(rows) if r["split"] == "dev"]
    test = [i for i, r in enumerate(rows) if r["split"] == "test"]

    # scores: higher = more supported; a claim is flagged unsupported if score < threshold
    methods = {"NLI only": [x["entailment"] for x in results],
               "numbers+entities only": [1.0 if x["numbers_ok"] and x["entities_ok"] else 0.0 for x in results],
               "combined": [x["score"] for x in results]}
    thresholds = [round(0.05 * i, 2) for i in range(1, 20)]

    print(f"claims: {len(rows)}  (dev {len(dev)}, test {len(test)}); positive class = unsupported\n")
    print(f"{'method':<24}{'threshold (dev)':>16}{'precision':>11}{'recall':>8}{'F1':>7}{'accuracy':>10}   <- TEST")
    chosen = {}
    for name, score in methods.items():
        best = max(thresholds, key=lambda t: prf([score[i] < t for i in dev], [gold[i] for i in dev])[2])
        chosen[name] = best
        p, r, f1, acc = prf([score[i] < best for i in test], [gold[i] for i in test])
        print(f"{name:<24}{best:>16}{p:>11.3f}{r:>8.3f}{f1:>7.3f}{acc:>10.3f}")

    print("\nthreshold sweep for 'combined' on DEV (F1 for unsupported):")
    print("   " + "  ".join(f"{t}:{prf([methods['combined'][i] < t for i in dev], [gold[i] for i in dev])[2]:.2f}"
                            for t in thresholds[::2]))

    t = chosen["combined"]
    print(f"\ncombined verifier on TEST, accuracy per claim type (threshold {t}):")
    for kind in ["verbatim", "number_changed", "entity_swapped", "wrong_citation"]:
        idx = [i for i in test if rows[i]["type"] == kind]
        ok = sum((methods["combined"][i] < t) == gold[i] for i in idx)
        print(f"   {kind:<16} {ok}/{len(idx)}")
    print("\nerrors of the combined verifier on TEST:")
    for i in test:
        if (methods["combined"][i] < t) != gold[i]:
            x = results[i]
            print(f"   {rows[i]['claim_id']} [{rows[i]['type']}] label {rows[i]['label']}  entail {x['entailment']:.2f} "
                  f"numbers {x['numbers_ok']} entities {x['entities_ok']}  {rows[i]['claim'][:70]}")