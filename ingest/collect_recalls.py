import requests, json, time, pathlib, csv
from datetime import datetime

MAKES = ["BMW", "MERCEDES-BENZ", "VOLKSWAGEN", "AUDI", "PORSCHE"]
YEARS = range(2020, 2027)
CAP_PER_MAKE = 10            # keeps the dataset balanced

BASE = "https://api.nhtsa.gov"
RAW = pathlib.Path("data/raw/nhtsa")
META = pathlib.Path("data/metadata")
RAW.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)


def get_results(url, params):
    """Read the JSON body even when the status code is 400."""
    r = requests.get(url, params=params, timeout=30)
    try:
        body = r.json()
    except ValueError:
        print("  real error:", r.status_code, r.url)
        return [], r.url
    if "results" not in body:
        print("  real error:", r.status_code, body.get("Message"))
        return [], r.url
    return body["results"], r.url      # may be an empty list, that is fine


campaigns = {}                          # campaign number -> (record, url)
per_make = {m: 0 for m in MAKES}

for make in MAKES:
    for year in YEARS:
        if per_make[make] >= CAP_PER_MAKE:
            break
        models, _ = get_results(f"{BASE}/products/vehicle/models",
                                {"modelYear": year, "make": make, "issueType": "r"})
        for m in models:
            if per_make[make] >= CAP_PER_MAKE:
                break
            model = m.get("model")
            recalls, url = get_results(f"{BASE}/recalls/recallsByVehicle",
                                       {"make": make, "model": model, "modelYear": year})
            for rec in recalls:
                cid = rec.get("NHTSACampaignNumber")
                if cid and cid not in campaigns and per_make[make] < CAP_PER_MAKE:
                    campaigns[cid] = (rec, url)
                    per_make[make] += 1
            time.sleep(0.3)
        print(make, year, "->", per_make[make], "unique so far")

today = datetime.now().strftime("%Y-%m-%d")
rows = []
for i, (cid, (rec, url)) in enumerate(sorted(campaigns.items()), start=1):
    filename = f"{cid}.json"
    (RAW / filename).write_text(json.dumps(rec, indent=2))   # original, unchanged
    try:
        iso = datetime.strptime(rec["ReportReceivedDate"], "%d/%m/%Y").strftime("%Y-%m-%d")
    except Exception:
        iso = ""
    rows.append({
        "doc_id": f"NHTSA{i:03d}", "campaign": cid, "make": rec.get("Make"),
        "manufacturer": rec.get("Manufacturer"), "component": rec.get("Component"),
        "report_date": iso, "market": "United States", "format": "JSON",
        "source_url": url, "retrieval_date": today, "filename": filename,
    })

with open(META / "nhtsa_catalogue.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print("\nTOTAL unique campaigns:", len(campaigns))
print(per_make)