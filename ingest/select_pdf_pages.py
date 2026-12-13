"""Step 9 - choose which PDF pages enter the corpus.

Rule: keep a page if it mentions our disruption topics at least MIN_HITS times
(counting all strong terms together) and has at least 50 words.
"supplier" and "supply chain" are NOT strong terms: they appear on most pages
of a report (codes of conduct, human rights), so they say little about disruptions.
Run from the repository root:  python ingest/select_pdf_pages.py
"""
import json
import pathlib
import random
import re

IN_DIR = pathlib.Path("data/processed/pdf_pages")
OUT_DIR = pathlib.Path("data/processed/pdf_selected")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRONG_TERMS = {
    "semiconductor": r"\bsemiconductors?\b",
    "chip": r"\b(micro)?chips?\b",
    "shortage": r"\bshortages?\b",
    "bottleneck": r"\bbottlenecks?\b",
    "disruption": r"\bdisrupt(ion|ions|ed)\b",
    "recall": r"\brecall(s|ed)?\b",
    "battery cell": r"\bbattery cells?\b",
}
MIN_HITS = 2          # chosen threshold (the table below shows 1, 2 and 3)
MIN_WORDS = 50
NHTSA_WORDS = 8792    # 62 records x 141.8 words (decision log D1)


def count_hits(text):
    """How often each strong term occurs on the page (case-insensitive)."""
    return {term: len(re.findall(pattern, text, flags=re.IGNORECASE))
            for term, pattern in STRONG_TERMS.items()}


all_kept, total_words = [], 0
print(f"{'report':<28}{'pages':>6}{'>=1':>6}{'>=2':>6}{'>=3':>6}   words kept (>= {MIN_HITS})")
for f in sorted(IN_DIR.glob("*_pages.json")):
    doc = json.loads(f.read_text(encoding="utf-8"))
    scored = []
    for p in doc["pages"]:
        if p["n_words"] < MIN_WORDS:
            continue
        hits = count_hits(p["text"])
        scored.append((sum(hits.values()), p, hits))

    kept = [dict(p, strong_hits={t: n for t, n in hits.items() if n})
            for total, p, hits in scored if total >= MIN_HITS]
    words = sum(p["n_words"] for p in kept)
    total_words += words
    all_kept += [(doc["source_file"], p) for p in kept]

    out = {k: v for k, v in doc.items() if k != "pages"}
    out["selection_rule"] = f">= {MIN_HITS} strong-term hits, >= {MIN_WORDS} words"
    out["pages"] = kept
    (OUT_DIR / f.name.replace("_pages.json", "_selected.json")).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    n1, n2, n3 = [sum(1 for total, _, _ in scored if total >= k) for k in (1, 2, 3)]
    print(f"{doc['source_file']:<28}{len(doc['pages']):>6}{n1:>6}{n2:>6}{n3:>6}   {words:,}")

share = total_words / (total_words + NHTSA_WORDS)
print(f"\nPDF words kept: {total_words:,}  -> PDF share of corpus: {share:.1%} (was 98.8 %)")

# Eye-check: 8 random kept pages. Judge each: is it about a disruption / recall / battery supply?
random.seed(42)
print("\n===== 8 random kept pages (judge: relevant yes/no) =====")
for name, p in random.sample(all_kept, min(8, len(all_kept))):
    snippet = " ".join(p["text"].split())[:300]
    print(f"\n[{name} p{p['page_number']}] hits={p['strong_hits']}\n   {snippet}")