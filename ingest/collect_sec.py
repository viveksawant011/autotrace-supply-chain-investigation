"""Download 10-K annual reports (fiscal years 2021 and 2022) from SEC EDGAR.

Why these companies: US-listed automotive suppliers that file 10-Ks with the SEC and
either supply the OEMs in our corpus or make automotive chips. Their 10-Ks discuss the
semiconductor shortage and name their main customers -> supplier -> OEM links.
SEC fair-access rules: identify yourself in the User-Agent, max 10 requests per second.
Run from the repository root:  python ingest/collect_sec.py
"""
import csv
import pathlib
import time
from datetime import date

import requests

TICKERS = ["APTV", "BWA", "LEA", "VC", "NXPI"]   # Aptiv, BorgWarner, Lear, Visteon, NXP
FISCAL_YEARS = ["2021", "2022"]                   # peak of the chip shortage
HEADERS = {"User-Agent": "AutoTrace student project Vivek Sawant vivekmaruti.sawant@stud.srh-university.de"}

RAW = pathlib.Path("data/raw/sec")
RAW.mkdir(parents=True, exist_ok=True)
CATALOGUE = pathlib.Path("data/metadata/sec_catalogue.csv")


def get(url):
    """GET with the required header; pause first to stay far below the SEC rate limit."""
    time.sleep(0.2)
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    return response


# 1. Ticker -> CIK (the SEC's permanent company number).
tickers = get("https://www.sec.gov/files/company_tickers.json").json()
cik_of = {row["ticker"]: row["cik_str"] for row in tickers.values()}

rows = []
for ticker in TICKERS:
    cik = cik_of[ticker]
    submissions = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    company = submissions["name"]

    # 2. Find the 10-K for each fiscal year. The newest filings are in "recent";
    #    older ones are in extra pages listed under "files" (loaded only if needed).
    found = {}
    pages = [submissions["filings"]["recent"]]
    extra = [f["name"] for f in submissions["filings"].get("files", [])]
    while pages:
        t = pages.pop()
        for form, acc, period, filed, doc in zip(t["form"], t["accessionNumber"],
                                                 t["reportDate"], t["filingDate"],
                                                 t["primaryDocument"]):
            year = period[:4]                    # reportDate = end of the fiscal year
            if form == "10-K" and year in FISCAL_YEARS and year not in found:
                found[year] = (acc, period, filed, doc)
        if len(found) < len(FISCAL_YEARS) and extra:
            pages.append(get(f"https://data.sec.gov/submissions/{extra.pop(0)}").json())

    # 3. Download each filing's main document, unchanged.
    for year in FISCAL_YEARS:
        if year not in found:
            print(f"NOT FOUND: {ticker} 10-K FY{year}")
            continue
        acc, period, filed, doc = found[year]
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"
        filename = f"{ticker.lower()}_10k_{year}.htm"
        content = get(url).content
        (RAW / filename).write_bytes(content)
        rows.append({
            "doc_prefix": f"{ticker}{year}", "company": company, "ticker": ticker, "cik": cik,
            "form": "10-K", "fiscal_year": year, "period_end": period, "filing_date": filed,
            "accession": acc, "source_url": url, "retrieval_date": date.today().isoformat(),
            "licence": "Public filing, SEC EDGAR (US public record); cited",
            "filename": filename, "size_kb": len(content) // 1024,
        })
        print(f"{ticker} FY{year}: filed {filed}, {len(content) // 1024:,} KB -> {filename}")

with open(CATALOGUE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print(f"\n{len(rows)} filings saved; catalogue -> {CATALOGUE}")