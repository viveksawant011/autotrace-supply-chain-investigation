"""SQLite storage for AutoTrace: one row per document, one row per chunk.

A "document" is the smallest unit we can cite: one recall, one report page,
one 10-K paragraph or one Wikipedia paragraph.
"""
import sqlite3

DB_PATH = "data/autotrace.db"
CHUNK_WORDS = 128     # ~170 subword tokens: fits MiniLM's 256-token limit (tuned later, Req G)
OVERLAP_WORDS = 32    # words shared by neighbouring chunks, so a sentence cut at a border is not lost

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id     TEXT PRIMARY KEY,   -- e.g. NHTSA_20V601000, BMW2022_p133, APTV2021_para57
    source     TEXT NOT NULL,      -- nhtsa | annual_report | sec_10k | wikipedia
    title      TEXT,
    company    TEXT,
    period     TEXT,               -- year the text is about (fiscal / report year)
    published  TEXT,               -- ISO date the source was published
    url        TEXT,
    licence    TEXT,
    text       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id    TEXT PRIMARY KEY,  -- doc_id + "_c" + number
    doc_id      TEXT NOT NULL REFERENCES documents(doc_id),
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    n_words     INTEGER NOT NULL
);
"""


def connect(path=DB_PATH):
    """Open the database and create the tables if they do not exist yet."""
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into windows of `size` words; neighbours share `overlap` words."""
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, len(words) - overlap, step)]


def add_document(conn, doc):
    """Insert one document and its chunks.
    Returns False if the doc_id is already stored, so running the loader again never
    creates duplicates. New documents can be added at any time (Req A: incremental)."""
    if conn.execute("SELECT 1 FROM documents WHERE doc_id = ?", (doc["doc_id"],)).fetchone():
        return False
    conn.execute("INSERT INTO documents VALUES (:doc_id, :source, :title, :company, :period, "
                 ":published, :url, :licence, :text)", doc)
    for i, chunk in enumerate(chunk_text(doc["text"])):
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                     (f"{doc['doc_id']}_c{i}", doc["doc_id"], i, chunk, len(chunk.split())))
    return True