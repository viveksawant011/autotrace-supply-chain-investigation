"""Step 28 - named entity recognition on every chunk (Req A).

spaCy's pretrained English model finds entities (ORG, DATE, MONEY, PERCENT, GPE, ...).
An EntityRuler with our company names runs BEFORE the statistical NER, so that
  (1) the companies in our corpus are always recognised as ORG, and
  (2) every name variant gets one canonical ID ("BMW Group", "BMW AG" -> BMW).
Run from the repository root:  python ingest/ner.py   (full rebuild of entities table)
"""
import collections
import re
import time

import spacy

from db import connect

COMPANIES = {
    "BMW": ["bmw", "bmw group", "bmw ag"],
    "Mercedes-Benz": ["mercedes-benz", "mercedes", "daimler", "mercedes-benz group", "mbusa", "mercedes-benz usa"],
    "Volkswagen": ["volkswagen", "vw", "volkswagen group"],
    "Audi": ["audi"], "Porsche": ["porsche"],
    "Ford": ["ford"], "General Motors": ["general motors", "gm"], "Stellantis": ["stellantis"],
    "Tesla": ["tesla"], "Toyota": ["toyota"],
    "Continental": ["continental", "continental ag", "contitech"], "Bosch": ["bosch"],
    "ZF": ["zf", "zf friedrichshafen"], "Aptiv": ["aptiv"], "BorgWarner": ["borgwarner"],
    "Lear": ["lear", "lear corporation"], "Visteon": ["visteon"],
    "NXP": ["nxp", "nxp semiconductors"], "Infineon": ["infineon", "infineon technologies"],
    "Renesas": ["renesas", "renesas electronics"],
    "TSMC": ["tsmc", "taiwan semiconductor manufacturing company"],
    "Samsung SDI": ["samsung sdi"], "CATL": ["catl", "contemporary amperex technology"],
    "LG Energy Solution": ["lg energy solution"], "Northvolt": ["northvolt"],
    "NHTSA": ["nhtsa", "national highway traffic safety administration"],
}
KEEP_LABELS = {"ORG", "GPE", "DATE", "MONEY", "PERCENT", "PRODUCT", "CARDINAL", "QUANTITY"}
YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
# Frequent false ORG predictions found in Step 27 (generic words, a disease, a PDF symbol)
NOT_ENTITIES = {"company", "the company", "group", "oem", "oems", "llc", "automotive", "covid-19", "›"}

SCHEMA = """CREATE TABLE IF NOT EXISTS entities (
    chunk_id  TEXT NOT NULL REFERENCES chunks(chunk_id),
    text      TEXT NOT NULL,      -- the entity as written
    label     TEXT NOT NULL,      -- ORG, DATE, MONEY, ...
    canonical TEXT,               -- company ID from our list (ORG only), else NULL
    year      INTEGER             -- year mentioned in a DATE entity, else NULL
)"""


def load_nlp():
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns([{"label": "ORG", "id": canonical,
                         "pattern": [{"LOWER": token} for token in variant.split()]}
                        for canonical, variants in COMPANIES.items() for variant in variants])
    return nlp


def extract_entities(conn, nlp):
    """Run NER on all chunks that have no entities yet; return how many were processed."""
    conn.execute(SCHEMA)
    todo = conn.execute("""SELECT chunk_id, text FROM chunks
                           WHERE chunk_id NOT IN (SELECT DISTINCT chunk_id FROM entities)""").fetchall()
    for (chunk_id, _), doc in zip(todo, nlp.pipe(text for _, text in todo)):
        for ent in doc.ents:
            if ent.label_ not in KEEP_LABELS or ent.text.lower() in NOT_ENTITIES:
                continue
            year = YEAR.search(ent.text) if ent.label_ == "DATE" else None
            conn.execute("INSERT INTO entities VALUES (?, ?, ?, ?, ?)",
                         (chunk_id, ent.text, ent.label_, ent.ent_id_ or None,
                          int(year.group()) if year else None))
    conn.commit()
    return len(todo)


if __name__ == "__main__":
    conn = connect()
    conn.execute(SCHEMA)
    conn.execute("DELETE FROM entities")   # script = full rebuild; the app calls extract_entities() for new chunks only
    start = time.perf_counter()
    n = extract_entities(conn, load_nlp())
    print(f"chunks processed: {n} in {time.perf_counter() - start:.1f} s")

    print("\nentities per label:")
    for label, count in conn.execute("SELECT label, COUNT(*) FROM entities GROUP BY label ORDER BY 2 DESC"):
        print(f"   {label:<10}{count:>7}")

    print("\nour companies (canonical ID): mentions in how many chunks")
    for canonical, chunks in conn.execute("""SELECT canonical, COUNT(DISTINCT chunk_id) FROM entities
                                             WHERE canonical IS NOT NULL GROUP BY canonical ORDER BY 2 DESC"""):
        print(f"   {canonical:<20}{chunks:>5}")

    print("\nmost frequent OTHER organisations (not in our list) - check for errors / missing names:")
    for text, count in conn.execute("""SELECT text, COUNT(*) FROM entities WHERE label = 'ORG'
                                       AND canonical IS NULL GROUP BY text ORDER BY 2 DESC LIMIT 15"""):
        print(f"   {count:>4}  {text}")

    years = collections.Counter(y for (y,) in conn.execute("SELECT year FROM entities WHERE year IS NOT NULL"))
    print("\nyears mentioned in DATE entities:", dict(sorted(years.items())))