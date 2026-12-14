"""Dense (semantic) retrieval: sentence embeddings + FAISS (Req B).

Each chunk becomes a 384-number vector (all-MiniLM-L6-v2) that represents its meaning.
Vectors are L2-normalised, so inner product = cosine similarity.
IndexFlatIP = exact search: the query is compared with every vector.
Incremental: chunks missing from the saved index are encoded and added; nothing is rebuilt.
Run from the repository root:  python retrieval/dense.py
"""
import json
import pathlib
import sqlite3
import time

import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = pathlib.Path("models/dense.faiss")
IDS_PATH = pathlib.Path("models/dense_ids.json")


class DenseIndex:
    def __init__(self, model_name=MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.index = faiss.IndexFlatIP(self.model.get_sentence_embedding_dimension())
        self.ids = []                                   # row number in FAISS -> chunk_id

    def encode(self, texts):
        return self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")

    def add(self, chunk_ids, texts):
        self.index.add(self.encode(texts))
        self.ids += list(chunk_ids)

    def search(self, query, k=10):
        scores, rows = self.index.search(self.encode([query]), k)
        return [(self.ids[r], float(s)) for r, s in zip(rows[0], scores[0]) if r != -1]


def build_from_db(path="data/autotrace.db"):
    """Load the saved index (if any) and add only the chunks it does not contain yet."""
    dense = DenseIndex()
    if INDEX_PATH.exists():
        dense.index = faiss.read_index(str(INDEX_PATH))
        dense.ids = json.loads(IDS_PATH.read_text())
    known = set(dense.ids)
    new = [(cid, text) for cid, text in sqlite3.connect(path).execute("SELECT chunk_id, text FROM chunks")
           if cid not in known]
    if new:
        dense.add([cid for cid, _ in new], [text for _, text in new])
        INDEX_PATH.parent.mkdir(exist_ok=True)
        faiss.write_index(dense.index, str(INDEX_PATH))
        IDS_PATH.write_text(json.dumps(dense.ids))
    print(f"dense index: {dense.index.ntotal} vectors ({len(new)} newly encoded)")
    return dense


if __name__ == "__main__":
    from bm25 import build_from_db as build_bm25

    start = time.perf_counter()
    dense = build_from_db()
    print(f"build/load time: {time.perf_counter() - start:.1f} s")
    bm25 = build_bm25()
    conn = sqlite3.connect("data/autotrace.db")
    text_of = dict(conn.execute("SELECT chunk_id, text FROM chunks"))

    for query in ["airbag recall", "chip crisis hits carmakers", "20V601000", "Renesas fire microcontroller"]:
        print(f"\nquery: {query}")
        for name, results in [("BM25 ", bm25.search(query, k=3)), ("dense", dense.search(query, k=3))]:
            for cid, score in results:
                print(f"   {name} {score:6.2f}  {cid:<36} {text_of[cid][:60]}")

    # airbag test: how many of the top 10 actually mention airbags (either spelling)?
    for name, results in [("BM25 ", bm25.search("airbag recall", 10)), ("dense", dense.search("airbag recall", 10))]:
        hits = sum(("airbag" in text_of[c].lower() or "air bag" in text_of[c].lower()) for c, _ in results)
        print(f"\n{name}: {hits}/10 of the top 10 for 'airbag recall' mention airbags", end="")
    print()