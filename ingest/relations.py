"""Relation extraction between companies (Req A).

Two simple extractors, both based on spaCy's dependency parse:
 1. customer rule : "<supplier>'s customers include <OEM>, <OEM> ..."  -> (supplier, supply, OEM)
                    In a 10-K "our customers" / "the Company's customers" means the filing company.
 2. SVO rule      : <company A> (subject) -- verb --> <company B> (object or 'to/from/for B')
                    -> (A, verb lemma, B), e.g. "CATL supplies cells to BMW" -> (CATL, supply, BMW)
"we" / "the Company" as a subject means the document's own company (light coreference, see D10).
Run from the repository root:  python ingest/relations.py   (full rebuild)
"""
import collections
import random

from db import connect
from ner import COMPANIES, load_nlp

OEMS = {"BMW", "Mercedes-Benz", "Volkswagen", "Audi", "Porsche", "Ford", "General Motors",
        "Stellantis", "Tesla", "Toyota"}
SELF_WORDS = {"we", "our", "company", "company's"}      # how a 10-K refers to itself

SCHEMA = """CREATE TABLE IF NOT EXISTS relations (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id),
    subject  TEXT NOT NULL,     -- canonical company
    relation TEXT NOT NULL,     -- verb lemma, e.g. supply (customer rule always gives supply)
    object   TEXT NOT NULL,     -- canonical company
    method   TEXT NOT NULL,     -- customer_rule | svo
    sentence TEXT NOT NULL      -- evidence
)"""


def canonical_of(name):
    """Map a document's company field (e.g. 'Visteon Corp') to our canonical ID, or None."""
    name = (name or "").lower()
    for canonical, variants in COMPANIES.items():
        if any(v in name for v in variants):
            return canonical
    return None


def relations_in_sentence(sent, doc_company):
    found = []
    company_at = {ent.root.i: ent.ent_id_ for ent in sent.ents if ent.ent_id_}

    def companies_in(token):
        """Canonical companies inside a token's subtree; 'we'/'the Company' -> document company."""
        names = {company_at[t.i] for t in token.subtree if t.i in company_at}
        if not names and doc_company and token.text.lower() in SELF_WORDS:
            names = {doc_company}
        return names

    for token in sent:
        # 1. customer rule
        # "customer service" / "customer support": customer is only a modifier (compound), not a relation
        if token.lemma_.lower() == "customer" and token.dep_ != "compound":
            owners = [c for c in token.children if c.dep_ == "poss"]
            supplier = next(iter(companies_in(owners[0])), None) if owners else doc_company
            for oem in set(company_at.values()) & OEMS:
                if supplier and oem != supplier:
                    found.append((supplier, "supply", oem, "customer_rule"))
        # 2. SVO rule
        if token.pos_ == "VERB":
            subjects = [c for c in token.children if c.dep_ == "nsubj"]
            objects = [c for c in token.children if c.dep_ in ("dobj", "dative")]
            objects += [g for c in token.children if c.dep_ == "prep" for g in c.children if g.dep_ == "pobj"]
            for s in subjects:
                for o in objects:
                    for a in companies_in(s):
                        for b in companies_in(o) - {a}:
                            found.append((a, token.lemma_.lower(), b, "svo"))
    return found


def extract_relations(conn, nlp, chunk_ids=None):
    """Extract relations for the given chunks (all chunks if None); return the number stored."""
    conn.execute(SCHEMA)
    if "lemmatizer" in nlp.disabled:
        nlp.enable_pipe("lemmatizer")              # NER switched it off; we need verb lemmas here
    rows = conn.execute("""SELECT c.chunk_id, c.text, d.company FROM chunks c
                           JOIN documents d ON d.doc_id = c.doc_id""").fetchall()
    if chunk_ids is not None:
        rows = [r for r in rows if r[0] in set(chunk_ids)]
    stored = 0
    for (chunk_id, _, company), doc in zip(rows, nlp.pipe(text for _, text, _ in rows)):
        for sent in doc.sents:
            for subj, rel, obj, method in set(relations_in_sentence(sent, canonical_of(company))):
                conn.execute("INSERT INTO relations VALUES (?, ?, ?, ?, ?, ?)",
                             (chunk_id, subj, rel, obj, method, sent.text))
                stored += 1
    conn.commit()
    return stored


if __name__ == "__main__":
    conn = connect()
    conn.execute(SCHEMA)
    conn.execute("DELETE FROM relations")          # script = full rebuild
    print("relations stored:", extract_relations(conn, load_nlp()))

    print("\nby method:", dict(conn.execute("SELECT method, COUNT(*) FROM relations GROUP BY method")))
    print("most frequent SVO verbs:",
          collections.Counter(r for (r,) in conn.execute(
              "SELECT relation FROM relations WHERE method = 'svo'")).most_common(10))

    print("\ndistinct facts (subject, relation, object) and in how many chunks:")
    for s, r, o, n in conn.execute("""SELECT subject, relation, object, COUNT(DISTINCT chunk_id)
                                      FROM relations GROUP BY 1, 2, 3 ORDER BY 4 DESC LIMIT 20"""):
        print(f"   {n:>3}  {s} --{r}--> {o}")

    rows = conn.execute("SELECT subject, relation, object, method, sentence FROM relations").fetchall()
    random.seed(7)
    print("\n===== 10 random relations (judge: correct yes/no) =====")
    for s, r, o, m, sentence in random.sample(rows, min(10, len(rows))):
        print(f"\n[{m}] {s} --{r}--> {o}\n   {sentence[:250]}")