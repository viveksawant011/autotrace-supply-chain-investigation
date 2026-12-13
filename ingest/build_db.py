"""Step 21 - load all four sources into data/autotrace.db.
Each loader turns one source into documents with the same fields.
Run from the repository root:  python ingest/build_db.py   (safe to run again)
"""
import csv
import json
import pathlib

from db import add_document, connect

META = pathlib.Path("data/metadata")
PROCESSED = pathlib.Path("data/processed")


def read_catalogue(name):
    with open(META / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def nhtsa_docs():
    for row in read_catalogue("nhtsa_catalogue.csv"):
        rec = json.loads(pathlib.Path("data/raw/nhtsa", row["filename"]).read_text(encoding="utf-8"))
        header = (f"Recall {rec['NHTSACampaignNumber']}: {rec['Make']} {rec['Model']} "
                  f"({rec['ModelYear']}). Component: {rec['Component']}.")
        body = " ".join(f"{field}: {rec[field]}" for field in ["Summary", "Consequence", "Remedy", "Notes"]
                        if rec.get(field))
        yield {"doc_id": f"NHTSA_{row['campaign']}", "source": "nhtsa",
               "title": f"NHTSA recall {row['campaign']}", "company": rec["Manufacturer"],
               "period": row["report_date"][:4], "published": row["report_date"],
               "url": row["source_url"], "licence": "US public domain (NHTSA)",
               "text": f"{header} {body}"}


def pdf_docs():
    for row in read_catalogue("pdf_catalogue.csv"):
        path = PROCESSED / "pdf_selected" / row["filename"].replace(".pdf", "_selected.json")
        for page in json.loads(path.read_text(encoding="utf-8"))["pages"]:
            n = page["page_number"]
            yield {"doc_id": f"{row['doc_prefix']}_p{n}", "source": "annual_report",
                   "title": f"{row['title']}, p. {n}", "company": row["company"],
                   "period": row["fiscal_year"], "published": row["publication_date"],
                   "url": f"{row['source_url']}#page={n}", "licence": row["licence"],
                   "text": " ".join(page["text"].split())}


def sec_docs():
    for row in read_catalogue("sec_catalogue.csv"):
        path = PROCESSED / "sec_selected" / row["filename"].replace(".htm", "_selected.json")
        for para in json.loads(path.read_text(encoding="utf-8"))["paragraphs"]:
            n = para["para_id"].rsplit("_para", 1)[1]
            yield {"doc_id": para["para_id"], "source": "sec_10k",
                   "title": f"{row['company']} 10-K FY{row['fiscal_year']}, paragraph {n}",
                   "company": row["company"], "period": row["fiscal_year"],
                   "published": row["filing_date"], "url": row["source_url"],
                   "licence": row["licence"], "text": para["text"]}


def wikipedia_docs():
    for row in read_catalogue("wikipedia_catalogue.csv"):
        path = PROCESSED / "wiki_selected" / row["filename"].replace(".html", "_selected.json")
        for para in json.loads(path.read_text(encoding="utf-8"))["paragraphs"]:
            n = para["para_id"].rsplit("_para", 1)[1]
            yield {"doc_id": para["para_id"], "source": "wikipedia",
                   "title": f"Wikipedia: {row['title']}, paragraph {n}", "company": None,
                   "period": None, "published": row["retrieval_date"], "url": row["source_url"],
                   "licence": row["licence"], "text": para["text"]}


conn = connect()
for name, loader in [("nhtsa", nhtsa_docs), ("annual_report", pdf_docs),
                     ("sec_10k", sec_docs), ("wikipedia", wikipedia_docs)]:
    added = sum(add_document(conn, doc) for doc in loader())
    print(f"{name:<14} new documents added: {added}")
conn.commit()

print(f"\n{'source':<14}{'docs':>6}{'chunks':>8}{'avg words/chunk':>17}")
for source, docs, chunks, avg_words in conn.execute("""
        SELECT d.source, COUNT(DISTINCT d.doc_id), COUNT(c.chunk_id), ROUND(AVG(c.n_words), 1)
        FROM documents d JOIN chunks c ON c.doc_id = d.doc_id
        GROUP BY d.source ORDER BY d.source"""):
    print(f"{source:<14}{docs:>6}{chunks:>8}{avg_words:>17}")