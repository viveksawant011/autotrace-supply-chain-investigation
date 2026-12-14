"""BM25 lexical retrieval, implemented from scratch (Req B).

score(q, d) = sum over query terms t of
              IDF(t) * f(t,d) * (k1 + 1) / ( f(t,d) + k1 * (1 - b + b * |d| / avgdl) )

  f(t,d)  how often term t occurs in chunk d          |d|    length of d in terms
  avgdl   average chunk length                        k1, b  tuning constants (1.5, 0.75)
  IDF(t) = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))      N chunks, n_t chunks containing t

The "1 +" inside the log keeps IDF positive. The textbook form ln((N - n + 0.5)/(n + 0.5))
becomes negative when a term occurs in more than half of the chunks, so a matching chunk
would score LOWER than a chunk without the term.
Run from the repository root:  python retrieval/bm25.py
"""
import collections
import math
import re
import sqlite3

from nltk.stem import PorterStemmer

STEMMER = PorterStemmer()
# Short, hand-made list of function words. NOT sklearn's list: that one contains content words
# such as "fire", "system", "bill" and "amount" ("Renesas fire" would lose "fire").
# Negations ("no", "not") are kept on purpose: they change meaning.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "by", "with", "at", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "which", "who", "what", "when", "where", "how", "but", "if", "than", "then", "there", "their",
    "they", "we", "our", "you", "your", "he", "she", "his", "her", "has", "have", "had", "do",
    "does", "did", "will", "would", "can", "could", "may", "might", "also", "such", "into", "about",
}


def tokenize(text):
    """Lower case, split into words (numbers and IDs kept), drop stop words, stem.
    "shortages" -> "shortag", "supplied" -> "suppli", "20V601000" -> "20v601000"."""
    return [STEMMER.stem(w) for w in re.findall(r"\w+", text.lower()) if w not in STOP_WORDS]


class BM25:
    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.postings = collections.defaultdict(dict)   # term -> {chunk_id: term frequency}
        self.length = {}                                 # chunk_id -> number of terms
        self.total_length = 0

    def add(self, chunk_id, text):
        """Index one chunk. Can be called at any time: new documents need no rebuild."""
        terms = tokenize(text)
        for term, tf in collections.Counter(terms).items():
            self.postings[term][chunk_id] = tf
        self.length[chunk_id] = len(terms)
        self.total_length += len(terms)

    def idf(self, term):
        n_t, N = len(self.postings.get(term, {})), len(self.length)
        return math.log(1 + (N - n_t + 0.5) / (n_t + 0.5))

    def search(self, query, k=10):
        """Return the k best (chunk_id, score) pairs for a query string."""
        avgdl = self.total_length / len(self.length)
        scores = collections.defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            for chunk_id, tf in self.postings.get(term, {}).items():   # only chunks containing the term
                norm = 1 - self.b + self.b * self.length[chunk_id] / avgdl
                scores[chunk_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


def build_from_db(path="data/autotrace.db"):
    index = BM25()
    for chunk_id, text in sqlite3.connect(path).execute("SELECT chunk_id, text FROM chunks"):
        index.add(chunk_id, text)
    return index


if __name__ == "__main__":
    # 1. Hand-checkable toy example: why the "1 +" matters.
    toy = BM25()
    for cid, text in [("A", "chip shortage hits car production"), ("B", "chip plant fire"),
                      ("C", "chip prices rise"), ("D", "battery recall")]:
        toy.add(cid, text)
    N, n = 4, 3                                     # "chip" occurs in 3 of 4 chunks
    print(f"IDF('chip'): textbook ln((N-n+.5)/(n+.5)) = {math.log((N - n + 0.5) / (n + 0.5)):.3f}"
          f"   ours ln(1+...) = {toy.idf('chip'):.3f}")
    print("toy search 'chip fire':", [(c, round(s, 3)) for c, s in toy.search("chip fire")])

    # 2. The real corpus.
    index = build_from_db()
    print(f"\nindexed chunks: {len(index.length)}   vocabulary: {len(index.postings):,} terms   "
          f"avg length: {index.total_length / len(index.length):.1f} terms")
    conn = sqlite3.connect("data/autotrace.db")
    for query in ["semiconductor shortage production", "Renesas fire microcontroller",
                  "20V601000", "airbag recall"]:
        print(f"\nquery: {query}")
        for chunk_id, score in index.search(query, k=3):
            title = conn.execute("""SELECT d.title FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                                    WHERE c.chunk_id = ?""", (chunk_id,)).fetchone()[0]
            print(f"   {score:6.2f}  {chunk_id:<40} {title}")