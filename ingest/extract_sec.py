"""Step 12 - turn the 10-K HTML filings into relevant text paragraphs.

1. HTML -> paragraphs: drop hidden XBRL data, end every block element (p, div, tr, li)
   with a line break, so each paragraph becomes one line of text.
2. Keep a paragraph (>= 25 words) if it
   - mentions a disruption term in a supply/production context, or
   - mentions customers AND names an OEM  -> supplier -> OEM relationship evidence.
Run from the repository root:  python ingest/extract_sec.py
"""
import csv
import json
import pathlib
import random
import re
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

RAW = pathlib.Path("data/raw/sec")
CATALOGUE = pathlib.Path("data/metadata/sec_catalogue.csv")
OUT_DIR = pathlib.Path("data/processed/sec_selected")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STRONG_TERMS = {                      # identical to ingest/select_pdf_pages.py (D5)
    "semiconductor": r"\bsemiconductors?\b",
    "chip": r"\b(micro)?chips?\b",
    "shortage": r"\bshortages?\b",
    "bottleneck": r"\bbottlenecks?\b",
    "disruption": r"\bdisrupt(ion|ions|ed)\b",
    "recall": r"\brecall(s|ed)?\b",
    "battery cell": r"\bbattery cells?\b",
}
CUSTOMER = r"\bcustomers?\b"
OEMS = r"\b(BMW|Mercedes|Daimler|Volkswagen|VW|Audi|Porsche|Ford|General Motors|GM|Stellantis|Tesla|Toyota|Hyundai)\b"
MIN_WORDS = 25
SUPPLY_CONTEXT = r"\b(supply|supplies|suppliers?|production)\b"   # topic terms must appear in a supply context
OWN_NAME = r"\bNXP Semiconductors\b"   # a company name, not a topic: do not count it as a hit


def html_to_paragraphs(html):
    soup = BeautifulSoup(html, "lxml")
    # Hidden content: the inline-XBRL header (machine-readable facts), scripts, styles.
    for tag in soup.find_all(style=re.compile(r"display:\s*none")):
        tag.decompose()
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    # Block elements end with a line break; inline <span>s stay inside their paragraph.
    for tag in soup.find_all(["p", "div", "tr", "li", "br"]):
        tag.insert_after("\n")
    lines = (" ".join(line.split()) for line in soup.get_text().splitlines())
    return [ln for ln in lines if len(ln.split()) >= MIN_WORDS]


with open(CATALOGUE, encoding="utf-8") as f:
    catalogue = list(csv.DictReader(f))

all_kept = []
print(f"{'filing':<22}{'paras':>7}{'words':>9}{'kept':>6}{'kept words':>12}{'disrupt':>9}{'customer':>10}")
for row in catalogue:
    paragraphs = html_to_paragraphs((RAW / row["filename"]).read_text(encoding="utf-8", errors="ignore"))
    kept = []
    for number, text in enumerate(paragraphs, start=1):
        topic_text = re.sub(OWN_NAME, "NXP", text, flags=re.IGNORECASE)
        hits = {t: len(re.findall(p, topic_text, flags=re.IGNORECASE)) for t, p in STRONG_TERMS.items()}
        hits = {t: n for t, n in hits.items() if n}
        customer_link = bool(re.search(CUSTOMER, text, flags=re.IGNORECASE) and re.search(OEMS, text))
        supply_context = bool(re.search(SUPPLY_CONTEXT, text, flags=re.IGNORECASE))
        if (hits and supply_context) or customer_link:
            kept.append({
                "para_id": f"{row['doc_prefix']}_para{number}",
                "n_words": len(text.split()),
                "strong_hits": hits,
                "customer_link": customer_link,
                "text": text,
            })

    out = {
        "source_file": row["filename"],
        "company": row["company"],
        "ticker": row["ticker"],
        "fiscal_year": row["fiscal_year"],
        "total_paragraphs": len(paragraphs),
        "selection_rule": f">= {MIN_WORDS} words and ((strong term AND supply context) OR customer + OEM name)",
        "paragraphs": kept,
    }
    (OUT_DIR / row["filename"].replace(".htm", "_selected.json")).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    all_kept += kept

    n_disrupt = sum(1 for p in kept if p["strong_hits"])
    n_customer = sum(1 for p in kept if p["customer_link"])
    print(f"{row['filename']:<22}{len(paragraphs):>7}{sum(len(p.split()) for p in paragraphs):>9,}"
          f"{len(kept):>6}{sum(p['n_words'] for p in kept):>12,}{n_disrupt:>9}{n_customer:>10}")

print(f"\nTotal kept: {len(all_kept)} paragraphs, {sum(p['n_words'] for p in all_kept):,} words")

random.seed(7)   # new sample: not the paragraphs we used to design the rule
print("\n===== 10 random kept paragraphs (judge: relevant yes/no) =====")
for p in random.sample(all_kept, min(10, len(all_kept))):
    print(f"\n[{p['para_id']}] hits={p['strong_hits']} customer_link={p['customer_link']}\n   {p['text'][:350]}")