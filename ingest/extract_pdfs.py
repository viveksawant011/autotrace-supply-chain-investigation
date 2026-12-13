"""Step 5 - extract clean page text from the annual-report PDFs.

Decisions, measured in Step 4 (report/evidence/step4_extraction_comparison.txt):
  * Reading order: PDF content-stream order + de-hyphenation (method B):
    1.1 % glued-column lines vs 43.6 % for sort=True; ~2 ms/page vs ~744 ms/page for pymupdf4llm.
  * Page furniture (revised in Step 5b): a line is a header/footer only if BOTH
      - it sits in the top or bottom margin band of the page (position), and
      - it repeats on >= 10 % of the report's pages (frequency).
    Frequency alone (v1) deleted thousands of numeric table cells, because every
    number normalises to '#'.
Every page is saved. Choosing the relevant pages is a separate step.
Run from the repository root:  python ingest/extract_pdfs.py
"""
import collections
import json
import pathlib
import re

import pymupdf

RAW_PDF_DIR = pathlib.Path("data/raw/pdf")
OUT_DIR = pathlib.Path("data/processed/pdf_pages")
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEYWORDS = ["semiconductor", "supplier", "battery", "recall", "shortage", "chip", "supply chain"]

# Method B from Step 4, plus clipping to the visible page area.
# Ligatures are NOT preserved, so "ﬁ" becomes "fi" and words stay searchable.
FLAGS = pymupdf.TEXT_DEHYPHENATE | pymupdf.TEXT_MEDIABOX_CLIP

MARGIN = 0.10                      # top/bottom 10 % of the page height = margin band
BOILERPLATE_SHARE = 0.10           # margin line repeating on >= 10 % of pages -> page furniture
GAP = re.compile(r"\S {3,}\S")     # glued-column indicator from Step 4 (quality check)
ARROWS = re.compile(r"[↗→]")       # hyperlink arrows used in the reports
HAS_LETTER = re.compile(r"[^\W\d_]")  # any letter, in any alphabet


def normalise(line):
    """Comparison key for repeated lines: lower case, every number -> '#', single spaces.
    So 'BMW Group Report 2022 | 111' and '... | 112' count as the same line."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.lower())).strip()


def page_text_and_margin(page):
    """Return (lines, margin_lines) for one page.
    lines        : page text in content-stream order with de-hyphenation (method B).
    margin_lines : the LINES whose own position is inside the top/bottom margin band."""
    lines = [ln.strip() for ln in page.get_text("text", flags=FLAGS).splitlines() if ln.strip()]
    height = page.rect.height
    margin_lines = collections.Counter()
    for block in page.get_text("dict", flags=FLAGS)["blocks"]:
        for line in block.get("lines", []):            # image blocks have no "lines"
            y0, y1 = line["bbox"][1], line["bbox"][3]
            if y1 <= MARGIN * height or y0 >= (1 - MARGIN) * height:
                text = "".join(span["text"] for span in line["spans"]).strip()
                if text:
                    margin_lines[text] += 1
    return lines, margin_lines


for pdf_path in sorted(RAW_PDF_DIR.glob("*.pdf")):
    doc = pymupdf.open(pdf_path)
    parts = pdf_path.stem.split("_")                  # e.g. bmw_report_2022
    company = parts[0].upper()
    fiscal_year = parts[-1] if parts[-1].isdigit() else "unknown"

    # Pass 1: extract every page; count on how many pages each MARGIN line occurs.
    raw_pages = [page_text_and_margin(page) for page in doc]
    page_freq = collections.Counter()
    for _lines, margin_lines in raw_pages:
        page_freq.update({normalise(ln) for ln in margin_lines})
    min_pages = max(3, BOILERPLATE_SHARE * len(raw_pages))
    boilerplate = {key for key, n in page_freq.items() if n >= min_pages}

    # Pass 2: drop margin lines that are boilerplate; clean the rest.
    pages, removed, glued, n_lines, numeric_kept, glued_examples = [], 0, 0, 0, 0, []
    for page_number, (lines, margin_lines) in enumerate(raw_pages, start=1):
        # exact margin lines of THIS page that are boilerplate, with how often to remove each
        to_remove = collections.Counter(
            {ln: n for ln, n in margin_lines.items() if normalise(ln) in boilerplate})
        kept = []
        for ln in lines:
            if to_remove[ln] > 0:
                to_remove[ln] -= 1
                removed += 1
                continue
            ln = ARROWS.sub("", ln).strip()
            if ln:
                kept.append(ln)
        n_lines += len(kept)
        numeric_kept += sum(not HAS_LETTER.search(ln) for ln in kept)
        for ln in kept:
            if GAP.search(ln):
                glued += 1
                if len(glued_examples) < 3:
                    glued_examples.append(f"p{page_number}: {ln[:100]}")
        clean = "\n".join(kept)
        lower = clean.lower()
        pages.append({
            "page_number": page_number,
            "n_words": len(clean.split()),
            "matched_keywords": [kw for kw in KEYWORDS if kw in lower],
            "text": clean,
        })

    out = {
        "source_file": pdf_path.name,
        "company": company,
        "fiscal_year": fiscal_year,
        "total_pdf_pages": len(doc),
        "boilerplate_patterns": sorted(boilerplate),
        "pages": pages,
    }
    out_file = OUT_DIR / f"{pdf_path.stem}_pages.json"
    out_file.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Report ----
    words = [p["n_words"] for p in pages]
    step3_rule = sum(1 for p in pages if p["matched_keywords"] and len(p["text"]) > 200)
    semi = sum(1 for p in pages if "semiconductor" in p["matched_keywords"])
    near_empty = sum(1 for w in words if w < 50)
    print(f"\n=== {pdf_path.name} ({company}, FY{fiscal_year}) -> {out_file}")
    print(f"pages={len(pages)}  words={sum(words):,}  median words/page="
          f"{sorted(words)[len(words) // 2]}  near-empty pages (<50 words)={near_empty}")
    print(f"boilerplate patterns={len(boilerplate)}  line occurrences removed={removed:,} "
          f"({removed / len(pages):.1f} per page)  numeric-only lines kept={numeric_kept:,}")
    print(f"glued-column lines={glued}/{n_lines} ({glued / max(n_lines, 1):.1%})")
    print(f"pages Step-3 rule would keep={step3_rule}  pages with 'semiconductor'={semi}")
    print("top boilerplate patterns (check none is real content):")
    for key in sorted(boilerplate, key=lambda k: -page_freq[k])[:10]:
        print(f"   {page_freq[key]:>4} pages | {key[:90]}")
    print("glued-column examples:")
    for ex in glued_examples:
        print("   ", ex)