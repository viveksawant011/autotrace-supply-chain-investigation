"""AutoTrace pipeline: one call from question to verified, cited answer (or abstention).

  question -> intent (D16) -> multi-hop plan (D19) or routed retrieval (D15/D17)
           -> evidence builder: 5 sections (D20) -> verifier on every supported fact (D21)
           -> answer, or abstain if nothing is verified / coverage < 0.5
Switches for the ablations: strategy (router or fixed retriever), decompose, verify.
Run from the repository root:  python reasoning/pipeline.py
"""
import re
import sys
import time

sys.path.insert(0, "retrieval")
from decomposer import MultiHop                 # noqa: E402
from entity import parse_query                  # noqa: E402
from router import EXACT                        # noqa: E402
from relations import canonical_of              # noqa: E402
from evidence import EvidenceBuilder            # noqa: E402
from nli import NLI                             # noqa: E402
from verifier import Verifier, coverage, should_abstain   # noqa: E402

THRESHOLD = 0.5            # verifier: claim supported if score >= 0.5 (dev F1 flat for 0.05-0.95, D21)


class AutoTrace:
    def __init__(self):
        self.multihop = MultiHop()                        # contains the router and its 3 retrievers
        self.router = self.multihop.router
        nli = NLI()                                       # one NLI model shared by evidence + verifier
        self.builder = EvidenceBuilder(self.router.retrievers["dense"].model, nli)
        self.verifier = Verifier(nli)

    def supply_links(self, query, limit=5):
        """D27: for "which suppliers serve X" / "who are X's customers", the relation table (D11) holds the
        direct answer. Return its evidence sentences as candidate facts; the verifier still checks each one."""
        companies, _, relational = parse_query(query)
        if not (relational and companies):
            return []
        asks_customers = bool(re.search(r"customer|buy|sell", query, re.IGNORECASE))
        rows = []
        for side in (["subject"] if asks_customers else ["object"]) + ["subject", "object"]:   # fall back to both
            marks = ",".join("?" * len(companies))
            rows = self.builder.conn.execute(
                f"""SELECT DISTINCT r.sentence, r.chunk_id FROM relations r
                    WHERE r.relation = 'supply' AND r.{side} IN ({marks})""", sorted(companies)).fetchall()
            if rows:
                break
        facts, seen = [], set()
        for sentence, chunk_id in rows:
            if sentence in seen:
                continue
            seen.add(sentence)
            doc_id, title, url, period, company = self.builder.conn.execute(
                """SELECT d.doc_id, d.title, d.url, d.period, d.company FROM chunks c
                   JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id = ?""", (chunk_id,)).fetchone()
            facts.append({"text": sentence, "chunk_id": chunk_id, "doc_id": doc_id, "title": title, "url": url,
                          "period": period, "company": canonical_of(company), "coverage": 1})
        if facts:                                           # real similarity to the question, for display
            emb = self.builder.embedder.encode([query] + [f["text"] for f in facts], normalize_embeddings=True)
            for f, e in zip(facts, emb[1:]):
                f["score"] = float(e @ emb[0])
        return sorted(facts, key=lambda f: -f["score"])[:limit]

    def answer(self, query, strategy="auto", decompose=True, verify=True, k=8, focus=False):
        """focus (D27, added after the evaluation): an ID in the question limits the evidence to that document,
        and relational questions put the stored supply links first."""
        t = {}
        start = time.perf_counter()
        intent, prob = self.router.intent.predict(query) if self.router.intent else ("-", 0.0)
        plan, chunks = None, []
        if decompose and intent == "multi_hop":            # decomposition independent of the router ablation
            plan = self.multihop.run(query)
            chunks = [c for a in plan["answer"] for c in [a.get("link_evidence")] + a["exposure_evidence"] if c]
        # post-hoc fix 1 (after D23): decomposition ADDS evidence, it never replaces normal retrieval
        routed = [cid for cid, _, _ in self.router.search(query, k=k, strategy=strategy)[1]]
        chunks += [c for c in routed if c not in chunks]
        if focus:                                          # D27: "recall 21V096000" -> only that recall
            ids = [m.group().strip('"').upper() for m in EXACT.finditer(query)]
            own = [c for c in chunks if any(i in c.upper() for i in ids)]
            chunks = own or chunks
        t["retrieval"] = time.perf_counter() - start

        start = time.perf_counter()
        sections = self.builder.build(query, chunks, plan) if chunks else {
            "supported": [], "conflicting": [], "inferred": [], "missing": ["Nothing retrieved"], "uncertainty": []}
        if focus and chunks:
            links = self.supply_links(query)                # D27: stored relations answer "who supplies whom"
            if links:
                rest = [f for f in sections["supported"] if f["text"] not in {x["text"] for x in links}]
                sections["supported"] = (links + rest)[:5]
        t["evidence"] = time.perf_counter() - start

        start = time.perf_counter()
        facts = sections["supported"]
        if verify and facts:
            checks = self.verifier.check([(f["text"], f["chunk_id"]) for f in facts])
            for f, c in zip(facts, checks):
                f["verified"] = c["score"] >= THRESHOLD
                f["verifier_score"] = c["score"]
            verified = [f for f in facts if f["verified"]]
        else:
            verified = facts                                # ablation: trust every retrieved sentence
        cov = coverage(query, verified, plan)
        abstain = should_abstain(len(verified), cov) if verify else not facts
        t["verification"] = time.perf_counter() - start

        return {"query": query, "intent": intent, "intent_prob": prob, "plan": plan, "chunks": chunks,
                "sections": sections, "verified": verified, "coverage": cov, "abstain": abstain, "timing": t}


def show(r):
    print(f"\nQUESTION: {r['query']}\n   intent {r['intent']} ({r['intent_prob']:.2f})   coverage {r['coverage']:.2f}   "
          f"-> {'ABSTAIN' if r['abstain'] else 'ANSWER'}   "
          + "  ".join(f"{k} {v:.2f}s" for k, v in r["timing"].items()))
    s = r["sections"]
    print("   VERIFIED FACTS")
    for f in r["verified"]:
        print(f"     {f['text'][:110]}  [{f['title']}]")
    rejected = [f for f in s["supported"] if f.get("verified") is False]
    if rejected:
        print(f"   REJECTED BY VERIFIER: {len(rejected)}")
    print("   CONFLICTS")
    for x in s["conflicting"]:
        tag = "GENUINE" if x["reason"] == "genuine" else f"different {x['reason']} (not a contradiction)"
        print(f"     {tag}: {x['a']['title']}  vs  {x['b']['title']}")
    for name in ["inferred", "missing", "uncertainty"]:
        print(f"   {name.upper()}")
        for x in s[name]:
            print(f"     {x['text'] if isinstance(x, dict) else x}")


if __name__ == "__main__":
    system = AutoTrace()
    for q in ["Why did the semiconductor shortage reduce car production?",
              "What share of BorgWarner's sales came from Ford?",
              "Which carmakers could be hit if Aptiv runs short of chips?",
              "How many battery cells did Tesla buy from CATL in 2019?"]:
        show(system.answer(q))