"""Entity / date retrieval over the NER and relation tables (Req B).

The query is parsed for (1) our companies (same gazetteer as NER, D10), (2) years, and
(3) relation words (supplier, customer, ...). A chunk gets +1 for each company it mentions
(or whose own document belongs to that company: 10-Ks call themselves "the Company"),
+1 for each year it mentions or reports on, and +2 if it holds a stored supply relation of that
company and the query asks about relations.
Run from the repository root:  python retrieval/entity.py
"""
import collections
import re
import sqlite3
import sys

sys.path.insert(0, "ingest")                    # reuse the gazetteer and helpers from ingest/
from ner import COMPANIES                       # noqa: E402
from relations import canonical_of              # noqa: E402

YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
RELATION_WORDS = re.compile(r"\b(suppl\w*|customers?|vendors?|sources?|buy\w*)\b", re.IGNORECASE)


def parse_query(query):
    low = query.lower()
    companies = {c for c, variants in COMPANIES.items()
                 for v in variants if re.search(rf"\b{re.escape(v)}\b", low)}
    years = {int(y) for y in YEAR.findall(query)}
    return companies, years, bool(RELATION_WORDS.search(query))


class EntityRetriever:
    def __init__(self, path="data/autotrace.db"):
        self.conn = sqlite3.connect(path)
        # company -> chunks of its own documents (coreference fix for "the Company", D10)
        self.own_chunks = collections.defaultdict(set)
        for chunk_id, company in self.conn.execute(
                "SELECT c.chunk_id, d.company FROM chunks c JOIN documents d ON d.doc_id = c.doc_id"):
            if canonical_of(company):
                self.own_chunks[canonical_of(company)].add(chunk_id)

    def search(self, query, k=10):
        companies, years, relational = parse_query(query)
        scores = collections.Counter()
        for c in companies:
            mentioned = {cid for (cid,) in self.conn.execute(
                "SELECT DISTINCT chunk_id FROM entities WHERE canonical = ?", (c,))}
            for cid in mentioned | self.own_chunks[c]:
                scores[cid] += 1
            if relational:
                for (cid,) in self.conn.execute(
                        "SELECT DISTINCT chunk_id FROM relations WHERE relation = 'supply' AND (subject = ? OR object = ?)", (c, c)):
                    scores[cid] += 2
        for y in years:
            for (cid,) in self.conn.execute(
                    """SELECT chunk_id FROM entities WHERE year = ?
                       UNION SELECT c.chunk_id FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                       WHERE d.period = ?""", (y, str(y))):
                scores[cid] += 1
        # deterministic: ties broken by chunk_id (set order changes between Python runs)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]

    def facts(self, company):
        """Stored relations of a company: (subject, relation, object, number of chunks)."""
        return self.conn.execute("""SELECT subject, relation, object, COUNT(DISTINCT chunk_id)
                                    FROM relations WHERE subject = ? OR object = ?
                                    GROUP BY 1, 2, 3 ORDER BY 4 DESC""", (company, company)).fetchall()


if __name__ == "__main__":
    retriever = EntityRetriever()
    title_of = dict(retriever.conn.execute(
        "SELECT c.chunk_id, d.title FROM chunks c JOIN documents d ON d.doc_id = c.doc_id"))
    for query in ["Which suppliers serve BMW?", "What happened to Renesas in 2021?",
                  "Who are Visteon's customers?", "BMW semiconductor shortage 2022"]:
        companies, years, relational = parse_query(query)
        print(f"\nquery: {query}\n   parsed: companies={sorted(companies)} years={sorted(years)} relational={relational}")
        for cid, score in retriever.search(query, k=5):
            print(f"   {score:>2}  {cid:<40} {title_of[cid]}")
        for c in sorted(companies):
            print(f"   facts about {c}:", [f"{s} -{r}-> {o}" for s, r, o, _ in retriever.facts(c)][:8])