"""Step 4 - compare three PDF text-extraction methods on the same pages.

Methods
  A  current : page.get_text("text", sort=True)            (what check_pdfs.py does now)
  B  stream  : page.get_text("text") + de-hyphenation       (PDF content-stream order)
  C  layout  : pymupdf4llm.to_markdown(...)                 (layout analysis -> Markdown)

Pages: up to 2 pages per 2022 report that matched 'semiconductor' in Step 3
(disruption-relevant pages, so we judge quality where it matters most).
Run from the repository root:  python ingest/compare_pdf_extraction.py
"""
import json
import pathlib
import re
import time

import pymupdf
import pymupdf4llm

RAW_PDF_DIR = pathlib.Path("data/raw/pdf")
EXTRACTS = pathlib.Path("data/processed/pdf_extracts")

# Noise indicators (computed on the extracted text):
GAP = re.compile(r"\S {3,}\S")             # 3+ spaces inside a line -> columns glued side by side
HYPHEN_BREAK = re.compile(r"[a-z]-\s+[a-z]")    # split word: "semi-\nconductor" or "semi- conductor"
FOCUS = re.compile(r"semi-?\s*conductor", re.IGNORECASE)  # where to cut the excerpt for eye-checking


def method_a(doc, pno):
    return doc[pno].get_text("text", sort=True)


def method_b(doc, pno):
    return doc[pno].get_text("text", flags=pymupdf.TEXT_DEHYPHENATE)


def method_c(doc, pno):
    return pymupdf4llm.to_markdown(doc, pages=[pno], show_progress=False)


METHODS = {"A current": method_a, "B stream": method_b, "C layout": method_c}

# Choose sample pages from the Step 3 extracts.
sample = []
for f in sorted(EXTRACTS.glob("*_2022_filtered.json")):
    pages = json.load(open(f, encoding="utf-8"))["pages"]
    semi = [p["page_number"] for p in pages if "semiconductor" in p["matched_keywords"]]
    sample += [(f.name.replace("_filtered.json", ".pdf"), n) for n in semi[:2]]

totals = {m: {"gap": 0, "lines": 0, "hyph": 0, "sec": 0.0} for m in METHODS}

for pdf_name, page_number in sample:
    doc = pymupdf.open(RAW_PDF_DIR / pdf_name)
    pno = page_number - 1                      # PyMuPDF counts pages from 0
    print(f"\n################ {pdf_name}  page {page_number} ################")
    for name, fn in METHODS.items():
        t0 = time.perf_counter()
        text = fn(doc, pno)
        sec = time.perf_counter() - t0
        lines = [ln for ln in text.splitlines() if ln.strip()]
        gap_lines = sum(bool(GAP.search(ln)) for ln in lines)
        hyph = len(HYPHEN_BREAK.findall(text))
        t = totals[name]
        t["gap"] += gap_lines; t["lines"] += len(lines); t["hyph"] += hyph; t["sec"] += sec
        m = FOCUS.search(text)
        start = max(0, m.start() - 250) if m else 0
        excerpt = " ".join(text[start:start + 500].split())   # collapse whitespace for display
        print(f"\n[{name}] chars={len(text)}  lines={len(lines)}  "
              f"glued-column lines={gap_lines}  hyphen breaks={hyph}  time={sec*1000:.0f} ms")
        print("   ...", excerpt, "...")

print("\n================ SUMMARY over", len(sample), "pages ================")
print(f"{'method':<10} {'glued-column lines':>20} {'hyphen breaks':>14} {'ms/page':>9}")
for name, t in totals.items():
    share = t["gap"] / t["lines"] if t["lines"] else 0
    print(f"{name:<10} {t['gap']:>6} / {t['lines']:<5} ({share:5.1%}) {t['hyph']:>14} "
          f"{t['sec'] * 1000 / max(len(sample), 1):>9.0f}")