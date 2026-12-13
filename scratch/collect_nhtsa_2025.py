import requests
import json
import time

from pathlib import Path
from datetime import datetime, timezone

RECALLS_URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"

YEAR = 2025

# Only combinations that returned recall records
valid_combinations = {
    "BMW": [
        "430I",
        "430I XDRIVE",
        "840I"
    ],
    "MERCEDES-BENZ": [
        "AMG CLE53 4MATIC+",
        "AMG E 53 4MATIC+ WAGON",
        "AMG G63",
        "AMG GLA 35",
        "AMG GLC43",
        "AMG GLC43 4MATIC COUPE"
    ],
    "VOLKSWAGEN": [
        "ATLAS",
        "ATLAS CROSS SPORT",
        "ID.4",
        "JETTA",
        "TAOS",
        "TIGUAN"
    ],
    "AUDI": [
        "A6 ALLROAD",
        "A7"
    ],
    "PORSCHE": []
}

# Store raw and processed data
output_dir = Path("data/raw/nhtsa")
output_dir.mkdir(parents=True, exist_ok=True)

raw_responses = []
unique_campaigns = {}

total_records = 0

for manufacturer, models in valid_combinations.items():

    print(f"\nCollecting {manufacturer}...")

    for model in models:

        params = {
            "make": manufacturer,
            "model": model,
            "modelYear": YEAR
        }

        try:
            response = requests.get(
                RECALLS_URL,
                params=params,
                timeout=30
            )

            data = response.json()

            if response.status_code not in (200, 400):
                print(f"API ERROR: {model} — {response.status_code}")
                continue

            if data.get("Message") != "Results returned successfully":
                print(f"Unexpected response: {model}")
                continue

            results = data.get("results", [])

            raw_responses.append({
                "request_url": response.url,
                "manufacturer": manufacturer,
                "model": model,
                "model_year": YEAR,
                "market": "United States",
                "http_status": response.status_code,
                "response": data
            })

            total_records += len(results)

            for record in results:

                campaign_id = record.get("NHTSACampaignNumber")

                if not campaign_id:
                    print(f"WARNING: Missing campaign ID for {model}")
                    continue

                if campaign_id not in unique_campaigns:

                    unique_campaigns[campaign_id] = {
                        "campaign_id": campaign_id,
                        "manufacturer": manufacturer,
                        "model_year": YEAR,
                        "models": [],
                        "market": "United States",
                        "source": "NHTSA Recalls API",
                        "source_url": response.url,
                        "retrieved_at": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "raw_record": record
                    }

                campaign = unique_campaigns[campaign_id]

                if model not in campaign["models"]:
                    campaign["models"].append(model)

            print(f"{model}: {len(results)} records")

            time.sleep(0.2)

        except requests.RequestException as error:
            print(f"REQUEST FAILED: {model} — {error}")

# Save original API responses
raw_file = output_dir / "nhtsa_2025_raw_responses.json"

with open(raw_file, "w", encoding="utf-8") as file:
    json.dump(raw_responses, file, indent=4, ensure_ascii=False)

# Save unique recall campaigns
campaign_file = output_dir / "nhtsa_2025_campaigns.json"

with open(campaign_file, "w", encoding="utf-8") as file:
    json.dump(
        list(unique_campaigns.values()),
        file,
        indent=4,
        ensure_ascii=False
    )

# Final report
print("\n========== COLLECTION SUMMARY ==========")
print("Total API records:", total_records)
print("Unique recall campaigns:", len(unique_campaigns))
print("Duplicate records removed:", total_records - len(unique_campaigns))
print("Raw responses saved:", raw_file)
print("Unique campaigns saved:", campaign_file)