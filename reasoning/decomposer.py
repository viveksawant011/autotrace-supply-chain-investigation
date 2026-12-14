"""Multi-hop retrieval: decompose a question, retrieve per sub-question, combine (Req D).

Rule-based decomposition (3 patterns):
  A  supplier named, no OEM   "Which carmakers could be hit if Aptiv runs short of chips?"
       hop 1: stored relations  -> Aptiv's OEM customers (with evidence sentences)
       hop 2: for each OEM, retrieve "<OEM> <topic>" -> evidence of that OEM's exposure
  B  OEM named, no supplier   "Which suppliers of BMW were affected by the chip shortage?"
       hop 1: stored relations  -> BMW's suppliers
       hop 2: for each supplier, retrieve "<supplier> <topic>"
  C  otherwise (e.g. two companies): one sub-question per company
An answer entity is kept only if BOTH hops give evidence, so the answer depends on combined
evidence from different documents, never on a single passage.
Run from the repository root:  python reasoning/decomposer.py
"""
import re
import sqlite3
import sys

sys.path.insert(0, "retrieval")
from entity import parse_query                  # noqa: E402
from router import Router                       # noqa: E402

OEMS = {"BMW", "Mercedes-Benz", "Volkswagen", "Audi", "Porsche", "Ford", "General Motors",
        "Stellantis", "Tesla", "Toyota"}


def topic_of(query):
    """Fixed topic phrases, so every sub-question is a well-formed search."""
    q = query.lower()
    if re.search(r"chip|semiconductor|microcontroller|shortage", q):
        return "semiconductor chip shortage production impact"
    if re.search(r"batter", q):
        return "battery cell supply"
    return "supply chain disruption"


class MultiHop:
    def __init__(self, router=None, path="data/autotrace.db"):
        self.router = router or Router()
        self.conn = sqlite3.connect(path)
        self.entity = self.router.retrievers["entity"]

    def links(self, company, direction):
        """direction 'customers': company supplies X; 'suppliers': X supplies company."""
        col_known, col_other = ("subject", "object") if direction == "customers" else ("object", "subject")
        rows = self.conn.execute(f"""SELECT {col_other}, chunk_id, sentence FROM relations
                                     WHERE relation = 'supply' AND {col_known} = ?""", (company,)).fetchall()
        found = {}
        for other, chunk_id, sentence in rows:
            found.setdefault(other, (chunk_id, sentence))       # one evidence sentence per partner
        return found

    def mentions(self, chunk_id, company):
        """True if the chunk mentions the company or belongs to its own document."""
        hit = self.conn.execute("SELECT 1 FROM entities WHERE chunk_id = ? AND canonical = ?",
                                (chunk_id, company)).fetchone()
        return bool(hit) or chunk_id in self.entity.own_chunks[company]

    def doc_of(self, chunk_id):
        return self.conn.execute("SELECT doc_id FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()[0]

    def evidence_for(self, company, topic, k=2, exclude_doc=None):
        """Hop 2: retrieve '<company> <topic>'; keep chunks that really mention the company and
        come from a DIFFERENT document than the hop-1 link (so two documents are combined)."""
        _, results = self.router.search(f"{company} {topic}", k=20, strategy="hybrid")
        return [cid for cid, _, _ in results
                if self.mentions(cid, company) and self.doc_of(cid) != exclude_doc][:k]

    def run(self, query):
        companies, _, _ = parse_query(query)
        suppliers = sorted(c for c in companies if c not in OEMS)
        oems = sorted(c for c in companies if c in OEMS)
        topic = topic_of(query)
        plan = {"query": query, "topic": topic, "hops": [], "answer": []}

        if suppliers and not oems:
            pattern, start, direction = "A", suppliers[0], "customers"
        elif oems and not suppliers:
            pattern, start, direction = "B", oems[0], "suppliers"
        else:
            pattern, start, direction = "C", None, None
        plan["pattern"] = pattern

        if pattern in ("A", "B"):
            partners = self.links(start, direction)
            plan["hops"].append({"sub_question": f"Who are the {direction} of {start}?",
                                 "found": {p: cid for p, (cid, _) in partners.items()}})
            for partner, (link_chunk, sentence) in partners.items():
                # post-hoc fix 2 (after D23): search with the real question, not a fixed topic
                chunks = self.evidence_for(partner, query, exclude_doc=self.doc_of(link_chunk))
                plan["hops"].append({"sub_question": f"{partner}: {query}", "found": chunks})
                if chunks:                                   # both hops, two documents -> keep
                    plan["answer"].append({"entity": partner, "link_evidence": link_chunk,
                                           "link_sentence": sentence, "exposure_evidence": chunks})
        else:
            for company in sorted(companies) or ["(no company)"]:
                # pattern C: search with the real question; keep 4 candidates, the evidence builder ranks them
                chunks = self.evidence_for(company, query, k=4) if companies else []
                plan["hops"].append({"sub_question": f"{company}: {query}", "found": chunks})
                if chunks:
                    plan["answer"].append({"entity": company, "exposure_evidence": chunks})
        return plan
            


if __name__ == "__main__":
    mh = MultiHop()
    doc_of = dict(mh.conn.execute("SELECT chunk_id, doc_id FROM chunks"))
    for query in ["Which carmakers could be hit if Aptiv runs short of chips?",
                  "Which suppliers of BMW were affected by the chip shortage?",
                  "Compare how Visteon and Ford describe the semiconductor shortage"]:
        plan = mh.run(query)
        print(f"\nquery: {query}\n   pattern {plan['pattern']}, topic: '{plan['topic']}'")
        for hop in plan["hops"]:
            print(f"   - {hop['sub_question']:<62} -> {hop['found']}")
        docs = set()
        for a in plan["answer"]:
            used = [a.get("link_evidence")] + a["exposure_evidence"]
            docs |= {doc_of[c] for c in used if c}
            print(f"   ANSWER {a['entity']:<15} link: {a.get('link_evidence')}  exposure: {a['exposure_evidence']}")
        print(f"   documents combined: {len(docs)}")

        # single-shot comparison: which answer entities appear in the top 10 of ONE search?
        _, single = mh.router.search(query, k=10)
        covered = [a["entity"] for a in plan["answer"]
                   if any(mh.mentions(cid, a["entity"]) for cid, _, _ in single)]
        print(f"   single search top-10 mentions {len(covered)} of {len(plan['answer'])} answer entities: {covered}")