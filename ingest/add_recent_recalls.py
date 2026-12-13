import requests, json, time, pathlib, csv
from datetime import datetime

MAKES = ["BMW", "MERCEDES-BENZ", "VOLKSWAGEN", "AUDI", "PORSCHE"]
YEARS = [2026, 2025, 2024]
NEW_PER_MAKE = 3
MIN_REPORT_YEAR = 2024

BASE = "https://api.nhtsa.gov"
RAW = pathlib.Path("data/raw/nhtsa")
CATALOGUE = pathlib.Path("data/metadata/nhtsa_catalogue.csv")


def get_results(url, params):
    r = requests.get(url, params=params, timeout=30)
    try:
        body = r.json()
    except ValueError:
        print("  real error:", r.status_code, r.url)
        return [], r.url
    if "results" not in body:
        print("  real error:", r.status_code, body.get("Message"))
        return [], r.url
    return body["results"], r.url


# read the existing catalogue so we keep it and know what we already have
with open(CATALOGUE, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
have = {row["campaign"] for row in rows}
next_id = len(rows) + 1
today = datetime.now().strftime("%Y-%m-%d")
added = {m: 0 for m in MAKES}

for make in MAKES:
    for year in YEARS:
        if added[make] >= NEW_PER_MAKE:
            break
        models, _ = get_results(f"{BASE}/products/vehicle/models",
                                {"modelYear": year, "make": make, "issueType": "r"})
        for m in models:
            if added[make] >= NEW_PER_MAKE:
                break
            recalls, url = get_results(f"{BASE}/recalls/recallsByVehicle",
                                       {"make": make, "model": m.get("model"), "modelYear": year})
            for rec in recalls:
                cid = rec.get("NHTSACampaignNumber")
                if not cid or cid in have or added[make] >= NEW_PER_MAKE:
                    continue
                try:
                    d = datetime.strptime(rec["ReportReceivedDate"], "%d/%m/%Y")
                except Exception:
                    continue
                if d.year < MIN_REPORT_YEAR:
                    continue
                (RAW / f"{cid}.json").write_text(json.dumps(rec, indent=2))
                rows.append({
                    "doc_id": f"NHTSA{next_id:03d}", "campaign": cid,
                    "make": rec.get("Make"), "manufacturer": rec.get("Manufacturer"),
                    "component": rec.get("Component"),
                    "report_date": d.strftime("%Y-%m-%d"), "market": "United States",
                    "format": "JSON", "source_url": url, "retrieval_date": today,
                    "filename": f"{cid}.json",
                })
                have.add(cid); next_id += 1; added[make] += 1
                print("added", cid, make, d.year)
            time.sleep(0.3)

with open(CATALOGUE, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print("\nNew recalls added:", added)
print("Total in catalogue:", len(rows))