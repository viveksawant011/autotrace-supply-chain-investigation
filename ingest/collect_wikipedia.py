"""Step 16 - download Wikipedia articles (HTML) as background and cross-source evidence.

Why Wikipedia: openly licensed (CC BY-SA 4.0), covers the chip shortage and the
companies in our corpus, and reports facts independently of the companies' own reports
(useful for contradiction detection, Req E).
Provenance: we store the exact revision ID, so the permanent link always shows the
same text we used, even if the article is edited later.
Run from the repository root:  python ingest/collect_wikipedia.py
"""
import csv
import pathlib
import re
import time
from datetime import date

import requests

TITLES = [
    # the disruptions
    "2020–2023 global chip shortage",
    "2021–2023 global supply chain crisis",
    # chip makers
    "NXP Semiconductors", "Infineon Technologies", "Renesas Electronics",
    "Taiwan Semiconductor Manufacturing Company",
    # battery cell makers
    "Samsung SDI", "CATL", "LG Energy Solution", "Northvolt",
    # suppliers
    "Continental AG", "Aptiv", "BorgWarner", "Lear Corporation", "Visteon",
    "Robert Bosch GmbH", "ZF Friedrichshafen",
    # OEMs (the makes in our NHTSA data)
    "BMW", "Mercedes-Benz Group", "Volkswagen Group", "Audi", "Porsche",
    # recalls
    "National Highway Traffic Safety Administration",
]
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "AutoTrace student project Vivek Sawant vivekmaruti.sawant@stud.srh-university.de"}

RAW = pathlib.Path("data/raw/html")
RAW.mkdir(parents=True, exist_ok=True)
CATALOGUE = pathlib.Path("data/metadata/wikipedia_catalogue.csv")

# Reproducibility: if the catalogue exists, download exactly the revisions used in the project (oldid);
# otherwise (first run) download the current version of each article and record its revision ID.
pinned = {}
if CATALOGUE.exists():
    pinned = {r["title"]: r["revision_id"] for r in csv.DictReader(open(CATALOGUE, encoding="utf-8"))}

rows = []
for title in (pinned or TITLES):
    time.sleep(0.5)                                   # be polite to the API
    params = {"action": "parse", "prop": "text|revid", "format": "json", "formatversion": 2}
    if title in pinned:
        params["oldid"] = pinned[title]               # the exact text used in the project
    else:
        params.update(page=title, redirects=1)
    data = requests.get(API, params=params, headers=HEADERS, timeout=60).json()
    if "error" in data:
        print(f"NOT FOUND: {title}  ({data['error'].get('info')})")
        continue

    page = data["parse"]
    slug = re.sub(r"[^a-z0-9]+", "_", page["title"].lower()).strip("_")
    filename = f"wiki_{slug}.html"
    (RAW / filename).write_text(page["text"], encoding="utf-8")
    rows.append({
        "doc_prefix": f"WIKI_{slug}", "title": page["title"], "revision_id": page["revid"],
        "source_url": f"https://en.wikipedia.org/w/index.php?oldid={page['revid']}",
        "retrieval_date": date.today().isoformat(), "licence": "CC BY-SA 4.0 (Wikipedia)",
        "filename": filename, "size_kb": len(page["text"].encode()) // 1024,
    })
    print(f"{page['title']}: revision {page['revid']}, {rows[-1]['size_kb']} KB -> {filename}")

with open(CATALOGUE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"\n{len(rows)} of {len(TITLES)} articles saved; catalogue -> {CATALOGUE}")