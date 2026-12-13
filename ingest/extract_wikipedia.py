"""Step 19 - turn the Wikipedia articles into relevant text paragraphs.

HTML -> paragraphs: only the article's body paragraphs (<p>). Infoboxes, tables,
lists and the reference list are skipped; citation markers like [1] are removed.
Selection: strong term + supply context, or customer + OEM name (on non-OEM articles).
Run from the repository root:  python ingest/extract_wikipedia.py
"""
import csv
import json
import pathlib
import random
import re

from bs4 import BeautifulSoup

RAW = pathlib.Path("data/raw/html")
CATALOGUE = pathlib.Path("data/metadata/wikipedia_catalogue.csv")
OUT_DIR = pathlib.Path("data/processed/wiki_selected")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- selection rule: aligned with ingest/extract_sec.py (D6), refined in Steps 18-19 ----
STRONG_TERMS = {
    "semiconductor": r"\bsemiconductors?\b",
    "chip": r"\b(micro)?chips?\b",
    "shortage": r"\bshortages?\b",
    "bottleneck": r"\bbottlenecks?\b",
    "disruption": r"\bdisrupt(ion|ions|ed)\b",
    "recall": r"\brecall(s|ed)?\b",
    "battery cell": r"\bbattery cells?\b",
}
SUPPLY_CONTEXT = r"\b(supply|supplies|suppliers?|production)\b"
CUSTOMER = r"\bcustomers?\b"
OEMS = r"\b(BMW|Mercedes|Daimler|Volkswagen|VW|Audi|Porsche|Ford|General Motors|GM|Stellantis|Tesla|Toyota|Hyundai)\b"
# "X Semiconductor(s)" written with capitals is part of a company name, not a topic
# (NXP Semiconductors, WeEn Semiconductors, Vanguard International Semiconductor, Taiwan Semiconductor)
OWN_NAME = r"\b[A-Z][\w-]*\s+Semiconductors?\b"
MIN_WORDS = 25


def html_to_paragraphs(html):
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all("sup", class_="reference"):    # citation markers [1], [2] ...
        tag.decompose()
    paragraphs = []
    for p in soup.find_all("p"):                             # body paragraphs only
        text = " ".join(p.get_text().split())
        if len(text.split()) >= MIN_WORDS:
            paragraphs.append(text)
    return paragraphs


with open(CATALOGUE, encoding="utf-8") as f:
    catalogue = list(csv.DictReader(f))

all_kept = []
print(f"{'article':<48}{'paras':>6}{'words':>8}{'kept':>6}{'kept words':>12}")
for row in catalogue:
    paragraphs = html_to_paragraphs((RAW / row["filename"]).read_text(encoding="utf-8"))
    # In an OEM's own article (e.g. "BMW"), "customers" means car buyers, not a supplier link.
    is_oem_article = bool(re.search(OEMS, row["title"]))
    kept = []
    for number, text in enumerate(paragraphs, start=1):
        topic_text = re.sub(OWN_NAME, "COMPANY", text)
        hits = {t: len(re.findall(p, topic_text, flags=re.IGNORECASE)) for t, p in STRONG_TERMS.items()}
        hits = {t: n for t, n in hits.items() if n}
        supply_context = bool(re.search(SUPPLY_CONTEXT, text, flags=re.IGNORECASE))
        customer_link = (not is_oem_article
                         and bool(re.search(CUSTOMER, text, flags=re.IGNORECASE) and re.search(OEMS, text)))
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
        "title": row["title"],
        "revision_id": row["revision_id"],
        "total_paragraphs": len(paragraphs),
        "selection_rule": "D6 + skip customer_link on OEM articles + capitalized company-name mask",
        "paragraphs": kept,
    }
    (OUT_DIR / row["filename"].replace(".html", "_selected.json")).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    all_kept += kept
    print(f"{row['title'][:46]:<48}{len(paragraphs):>6}{sum(len(p.split()) for p in paragraphs):>8,}"
          f"{len(kept):>6}{sum(p['n_words'] for p in kept):>12,}")

print(f"\nTotal kept: {len(all_kept)} paragraphs, {sum(p['n_words'] for p in all_kept):,} words")

random.seed(13)   # final check: no more tuning after this sample
print("\n===== 10 random kept paragraphs (judge: relevant yes/no) =====")
for p in random.sample(all_kept, min(10, len(all_kept))):
    print(f"\n[{p['para_id']}] hits={p['strong_hits']} customer_link={p['customer_link']}\n   {p['text'][:350]}")