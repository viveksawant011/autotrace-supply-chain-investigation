"""Where does the BMW 2025 navigation bar sit on pages where it was NOT removed?"""
import json
import pymupdf

PDF = "data/raw/pdf/bmw_report_2025.pdf"
PAGES = "data/processed/pdf_pages/bmw_report_2025_pages.json"
TARGET = "combined management report"          # one item of the navigation bar

pages = json.load(open(PAGES, encoding="utf-8"))["pages"]
still = [p["page_number"] for p in pages
         if any(ln.strip().lower() == TARGET for ln in p["text"].splitlines())]
print(f"pages whose clean text still contains '{TARGET}': {len(still)}/{len(pages)}  first: {still[:5]}")

doc = pymupdf.open(PDF)
for pn in still[:3]:
    page = doc[pn - 1]
    w, h = page.rect.width, page.rect.height
    print(f"\n--- page {pn} ---")
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:                       # 0 = text block, 1 = image block
            continue
        texts = ["".join(s["text"] for s in ln["spans"]) for ln in b["lines"]]
        if any(t.strip().lower() == TARGET for t in texts):
            x0, y0, x1, y1 = b["bbox"]
            print(f"BLOCK  y0={y0/h:.3f}  y1={y1/h:.3f}  x0={x0/w:.3f}  x1={x1/w:.3f}  lines={len(texts)}")
            for ln, t in list(zip(b["lines"], texts))[:12]:
                print(f"   line  y0={ln['bbox'][1]/h:.3f}  y1={ln['bbox'][3]/h:.3f} | {t[:60]}")