"""Evidence builder: five separate answer sections with citations (Req E).

  supported    sentences from retrieved chunks that match the question (MiniLM cosine), each cited
  conflicting  pairs of retrieved sentences that NLI calls "contradiction", each with a reason tag:
                 entity  - the sentences are about different companies
                 period  - different reporting period (document period or years in the text)
                 scope   - different kind of figure (percent vs money)
                 genuine - same company, same period, same kind of figure -> a real conflict
               Why the tag: NLI alone called FY2021-vs-FY2022 figures contradictions (D18).
  inferred     multi-hop conclusions ("X may be affected") built from a link + exposure evidence
  missing      asked-about companies/years or multi-hop partners with no evidence
  uncertainty  warnings: weak matches, single source, genuine conflicts
Run from the repository root:  python reasoning/evidence.py
"""
import csv
import itertools
import re
import sqlite3
import sys

sys.path.insert(0, "retrieval")
from entity import parse_query                  # noqa: E402  (also puts ingest/ on the path)
from nli import NLI                             # noqa: E402
from relations import canonical_of              # noqa: E402

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
YEAR = re.compile(r"\b(?:19[5-9]\d|20[0-4]\d)\b")
MIN_SIM = 0.35            # sentence must be at least this similar to the question to count as support
PAIR_SIM = 0.6            # only sentences about the same thing are checked for conflicts


def units(text):
    found = set()
    if re.search(r"%|\bpercent", text):
        found.add("percent")
    if re.search(r"[$€]|\b(million|billion)\b", text):
        found.add("money")
    return found


def conflict_reason(a, b):
    """a, b: {'text', 'period', 'company'}. Why do two 'contradicting' statements differ?"""
    if a.get("company") and b.get("company") and a["company"] != b["company"]:
        return "entity"                                 # each statement is about its own company's figures
    ca = parse_query(a["text"])[0] | ({a["company"]} if a.get("company") else set())
    cb = parse_query(b["text"])[0] | ({b["company"]} if b.get("company") else set())
    if ca and cb and not ca & cb:
        return "entity"
    if a["period"] and b["period"]:                     # both documents have a reporting period
        if a["period"] != b["period"]:
            return "period"
    else:                                               # e.g. Wikipedia: use the years in the text
        ya, yb = set(YEAR.findall(a["text"])), set(YEAR.findall(b["text"]))
        if ya and yb and not ya & yb:
            return "period"
    ua, ub = units(a["text"]), units(b["text"])
    if ua and ub and not ua & ub:
        return "scope"
    return "genuine"


class EvidenceBuilder:
    def __init__(self, embedder, nli=None, path="data/autotrace.db"):
        self.embedder = embedder                        # the MiniLM model of the dense retriever
        self.nli = nli or NLI()
        self.conn = sqlite3.connect(path)

    def sentences(self, chunk_ids):
        out, seen = [], set()
        for cid in chunk_ids:
            doc_id, text, title, url, period, company = self.conn.execute(
                """SELECT d.doc_id, c.text, d.title, d.url, d.period, d.company FROM chunks c
                   JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id = ?""", (cid,)).fetchone()
            for s in SPLIT.split(text):
                s = s.strip()
                if len(s.split()) >= 6 and s not in seen:      # chunk overlap repeats sentences
                    seen.add(s)
                    out.append({"text": s, "chunk_id": cid, "doc_id": doc_id, "title": title,
                                "url": url, "period": period, "company": canonical_of(company)})
        return out

    def build(self, query, chunk_ids, plan=None, max_facts=5):
        cands = self.sentences(chunk_ids)
        emb = self.embedder.encode([query] + [c["text"] for c in cands], normalize_embeddings=True)
        for c, e in zip(cands, emb[1:]):
            c["score"] = float(e @ emb[0])
            c["vec"] = e                                    # keep the vector WITH its sentence (before sorting)

        # prefer sentences about ALL companies in the question (e.g. BorgWarner AND Ford), then similarity
        asked = parse_query(query)[0]
        for c in cands:
            about = parse_query(c["text"])[0] | ({c["company"]} if c["company"] else set())
            c["coverage"] = len(about & asked)
        cands.sort(key=lambda c: (-c["coverage"], -c["score"]))
        supported = [c for c in cands if c["score"] >= MIN_SIM][:max_facts]

        # conflicts: NLI on similar pairs among the 10 best sentences
        top, conflicting = cands[:10], []
        pairs = [(a, b) for a, b in itertools.combinations(top, 2)
            if a["doc_id"] != b["doc_id"] and float(a["vec"] @ b["vec"]) >= PAIR_SIM]
        if pairs:
            for (a, b), (label, probs) in zip(pairs, self.nli.predict([(a["text"], b["text"]) for a, b in pairs])):
                if label == "contradiction":
                    conflicting.append({"a": a, "b": b, "prob": probs["contradiction"],
                                        "reason": conflict_reason(a, b)})

        inferred, missing = [], []
        if plan:
            for ans in plan["answer"]:
                if ans.get("link_evidence"):
                    inferred.append({"text": f"{ans['entity']} may be affected by {plan['topic']}: "
                                             f"it is linked to the supplier/customer chain and has exposure evidence.",
                                     "cites": [ans["link_evidence"]] + ans["exposure_evidence"]})
            missing += [f"No exposure evidence found for {h['sub_question'].split(':')[0]}"
                        for h in plan["hops"][1:] if not h["found"]]
        companies, years, _ = parse_query(query)
        found_text = " ".join(c["text"] for c in supported)
        covered = parse_query(found_text)[0] | {c["company"] for c in supported if c["company"]}
        missing += [f"No supporting sentence mentions {c}" for c in sorted(companies) if c not in covered]
        missing += [f"No supporting sentence about {y}" for y in sorted(years)
                    if str(y) not in found_text and str(y) not in {c["period"] for c in supported}]

        uncertainty = []
        if not supported:
            uncertainty.append("No sufficiently similar evidence: abstain or retrieve more.")
        elif supported[0]["score"] < 0.5:
            uncertainty.append(f"Best evidence is only a weak match (similarity {supported[0]['score']:.2f}).")
        if supported and len({c["doc_id"] for c in supported}) == 1:
            uncertainty.append("All supporting sentences come from a single document.")
        if any(c["reason"] == "genuine" for c in conflicting):
            uncertainty.append("Sources genuinely conflict: the answer depends on which source is trusted.")
        return {"supported": supported, "conflicting": conflicting, "inferred": inferred,
                "missing": missing, "uncertainty": uncertainty}


def show(result):
    print("   SUPPORTED FACTS")
    for c in result["supported"]:
        print(f"     ({c['score']:.2f}) {c['text'][:110]}  [{c['title']}]")
    print("   CONFLICTING EVIDENCE")
    for x in result["conflicting"]:
        label = "GENUINE CONFLICT" if x["reason"] == "genuine" else f"not a contradiction: different {x['reason']}"
        print(f"     {label} (NLI {x['prob']:.2f})\n       A: {x['a']['text'][:90]} [{x['a']['title']}]"
              f"\n       B: {x['b']['text'][:90]} [{x['b']['title']}]")
    print("   INFERRED")
    for x in result["inferred"]:
        print(f"     {x['text']}  cites {x['cites']}")
    print("   MISSING INFORMATION")
    for x in result["missing"]:
        print(f"     {x}")
    print("   UNCERTAINTY")
    for x in result["uncertainty"]:
        print(f"     {x}")


if __name__ == "__main__":
    from decomposer import MultiHop
    conn = sqlite3.connect("data/autotrace.db")
    nli = NLI()

    # 1. Evaluate the reason check on the 55 labelled pairs (genuine contradiction = positive class).
    meta = {d: (p, canonical_of(c)) for d, p, c in conn.execute("SELECT doc_id, period, company FROM documents")}
    rows = list(csv.DictReader(open("data/nli/pairs.csv", encoding="utf-8")))

    def side(doc_id, text):
        period, company = meta.get(re.sub(r"_[ce]$", "", doc_id), (None, None))   # _c/_e = constructed
        return {"text": text, "period": period, "company": company}
    preds = nli.predict([(r["premise"], r["hypothesis"]) for r in rows])
    gold = [r["label"] == "contradiction" for r in rows]
    nli_only = [label == "contradiction" for label, _ in preds]
    with_check = [n and conflict_reason(side(r["premise_id"], r["premise"]),
                                        side(r["hypothesis_id"], r["hypothesis"])) == "genuine"
                  for n, r in zip(nli_only, rows)]
    print("genuine-contradiction detection on 55 pairs:")
    for name, pred in [("NLI only", nli_only), ("NLI + reason check", with_check)]:
        tp = sum(p and g for p, g in zip(pred, gold))
        prec, rec = tp / max(sum(pred), 1), tp / max(sum(gold), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print(f"   {name:<20} flagged {sum(pred):>2}  precision {prec:.3f}  recall {rec:.3f}  F1 {f1:.3f}")

    # 2. Demo: two questions through the whole chain.
    mh = MultiHop()
    builder = EvidenceBuilder(mh.router.retrievers["dense"].model, nli)
    for query in ["What share of BorgWarner's sales came from Ford?",
                  "Which carmakers could be hit if Aptiv runs short of chips?"]:
        plan = mh.run(query) if mh.router.intent and mh.router.intent.predict(query)[0] == "multi_hop" else None
        if plan:
            chunks = [c for a in plan["answer"] for c in [a.get("link_evidence")] + a["exposure_evidence"] if c]
        else:
            chunks = [cid for cid, _, _ in mh.router.search(query, k=8)[1]]
        print(f"\nQUESTION: {query}   ({'multi-hop plan' if plan else 'single retrieval'})")
        show(builder.build(query, chunks, plan))