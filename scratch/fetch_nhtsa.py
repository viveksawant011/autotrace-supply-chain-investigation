
import requests
import json
from pathlib import Path

# NHTSA API endpoint
URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"

# Search parameters
params = {
    "make": "bmw",
    "model": "x5",
    "modelYear": 2025
}

# Request recall data
response = requests.get(URL, params=params, timeout=30)

# Check whether the request succeeded
response.raise_for_status()

# Convert API response into Python data
data = response.json()

# Create output directory
output_dir = Path("data/raw/nhtsa")
output_dir.mkdir(parents=True, exist_ok=True)

# Save original response as JSON
output_file = output_dir / "bmw_x5_2025.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(data, file, indent=4, ensure_ascii=False)

print("Total recalls:", data["Count"])
print("Saved to:", output_file)
