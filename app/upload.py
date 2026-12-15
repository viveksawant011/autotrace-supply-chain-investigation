"""Add an uploaded file to the knowledge base, incrementally (Req A + app).

  file -> text (one document per PDF page, like the annual reports; one per .txt file)
       -> document type (TF-IDF classifier, D8; "unknown" if confidence < 0.5)
       -> near-duplicate check (word 5-gram Jaccard >= 0.8 against stored documents, D7)
       -> store + chunk (db.add_document) -> NER -> relations -> BM25 + dense + entity indexes
Nothing is rebuilt: only the new chunks are processed.
Uploads are stored with source = 'upload'.  Before re-running the frozen evaluation:
    python app/upload.py reset        (removes all uploads; the dense index is rebuilt on next start)
"""
import datetime
import json
import pathlib
import re
import sys

import faiss
import joblib
import pymupdf

sys.path.insert(0, "ingest")
sys.path.insert(0, "retrieval")
from db import add_document, connect               # noqa: E402
from dense import IDS_PATH, INDEX_PATH             # noqa: E402
from ner import extract_entities                   # noqa: E402
from relations import canonical_of, extract_relations   # noqa: E402
from textprep import mask_names                    # noqa: E402

DOCTYPE = joblib.load("models/doctype.joblib")
UNKNOWN_BELOW = 0.5      # 4 classes -> chance = 0.25; below 0.5 the classifier is not confident
DUP_THRESHOLD = 0.8      # same threshold as dedup.py (D7)
MIN_WORDS = 30           # skip empty / cover pages
FLAGS = pymupdf.TEXT_DEHYPHENATE | pymupdf.TEXT_MEDIABOX_CLIP


def read_file(name, data):
    """Return [(part, text)]: one part per PDF page, one part for a text file."""
    if name.lower().endswith(".pdf"):
        pdf = pymupdf.open(stream=data, filetype="pdf")
        return [(f"p{i + 1}", " ".join(page.get_text("text", flags=FLAGS).split())) for i, page in enumerate(pdf)]
    return [("full", " ".join(data.decode("utf-8", errors="ignore").split()))]


def classify(text):
    """Document type + confidence. Names are masked exactly as in training (D8)."""
    probs = DOCTYPE.predict_proba([mask_names(text)])[0]
    best = probs.argmax()
    label = DOCTYPE.classes_[best] if probs[best] >= UNKNOWN_BELOW else "unknown"
    return label, float(probs[best])


# Same two helpers as ingest/dedup.py (importing dedup.py would run the whole batch script).
def shingles(text, k=5):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(max(1, len(words) - k + 1))}


def find_duplicate(conn, text):
    """Most similar stored document if Jaccard >= 0.8, else None. One new document against N stored
    documents is only N comparisons, so exact Jaccard is fast enough here (LSH is for all pairs)."""
    new = shingles(text)
    best = max(((doc_id, len(new & s) / len(new | s)) for doc_id, s in
                ((d, shingles(t)) for d, t in conn.execute("SELECT doc_id, text FROM documents"))),
               key=lambda x: x[1], default=None)
    return best if best and best[1] >= DUP_THRESHOLD else None


def ingest(conn, nlp, router, name, data, company=None, period=None):
    """Store one uploaded file; update every index. Returns a report (one row per stored part)."""
    stem = re.sub(r"\W+", "_", pathlib.Path(name).stem)[:40]
    conn.execute("CREATE TABLE IF NOT EXISTS duplicates (doc_id TEXT, duplicate_of TEXT, jaccard REAL, "
                 "PRIMARY KEY (doc_id, duplicate_of))")
    report, new_chunks = [], []
    for part, text in read_file(name, data):
        if len(text.split()) < MIN_WORDS:
            continue
        doc_id = f"UPL_{stem}_{part}"
        doc_type, confidence = classify(text)
        duplicate = find_duplicate(conn, text)              # check BEFORE storing (else it finds itself)
        stored = add_document(conn, {
            "doc_id": doc_id, "source": "upload", "title": f"{name}, {part} [{doc_type}]", "company": company,
            "period": period, "published": datetime.date.today().isoformat(), "url": None,
            "licence": "uploaded by user", "text": text})
        if stored:
            new_chunks += [c for (c,) in conn.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,))]
            if duplicate:                                   # recorded, not deleted (as in dedup.py)
                conn.execute("INSERT OR REPLACE INTO duplicates VALUES (?, ?, ?)", (doc_id, *duplicate))
        report.append({"document": doc_id, "words": len(text.split()), "type": doc_type,
                       "confidence": round(confidence, 2),
                       "duplicate of": f"{duplicate[0]} ({duplicate[1]:.2f})" if duplicate else "",
                       "status": "added" if stored else "already stored"})
    conn.commit()

    n_entities = n_relations = 0
    if new_chunks:
        before = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        extract_entities(conn, nlp)                         # only chunks without entities
        n_entities = conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0] - before
        n_relations = extract_relations(conn, nlp, new_chunks)
        update_indexes(conn, router, new_chunks, company)
    return report, len(new_chunks), n_entities, n_relations


def update_indexes(conn, router, chunk_ids, company):
    text_of = dict(conn.execute(f"SELECT chunk_id, text FROM chunks WHERE chunk_id IN "
                                f"({','.join('?' * len(chunk_ids))})", chunk_ids))
    for cid in chunk_ids:
        router.retrievers["bm25"].add(cid, text_of[cid])           # BM25: add postings, no rebuild
    dense = router.retrievers["dense"]
    dense.add(chunk_ids, [text_of[c] for c in chunk_ids])          # encode only the new chunks
    faiss.write_index(dense.index, str(INDEX_PATH))                # save, so a restart keeps them
    IDS_PATH.write_text(json.dumps(dense.ids))
    if canonical_of(company):                                      # "the Company" -> uploaded company
        router.retrievers["entity"].own_chunks[canonical_of(company)].update(chunk_ids)


def reset():
    """Remove every uploaded document; the dense index is rebuilt from the database on next start."""
    conn = connect()
    ids = [d for (d,) in conn.execute("SELECT doc_id FROM documents WHERE source = 'upload'")]
    for table in ("entities", "relations"):
        conn.execute(f"DELETE FROM {table} WHERE chunk_id IN (SELECT chunk_id FROM chunks c JOIN documents d "
                     f"ON d.doc_id = c.doc_id WHERE d.source = 'upload')")
    conn.execute("DELETE FROM duplicates WHERE doc_id LIKE 'UPL_%'")
    conn.execute("DELETE FROM chunks WHERE doc_id LIKE 'UPL_%'")
    conn.execute("DELETE FROM documents WHERE source = 'upload'")
    conn.commit()
    INDEX_PATH.unlink(missing_ok=True)
    IDS_PATH.unlink(missing_ok=True)
    print(f"removed {len(ids)} uploaded documents; dense index will be rebuilt on next start")


if __name__ == "__main__" and sys.argv[1:] == ["reset"]:
    reset()