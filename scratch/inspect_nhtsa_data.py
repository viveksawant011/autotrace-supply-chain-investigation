import requests

url = "https://api.nhtsa.gov/products/vehicle/models"

params = {
    "modelYear": 2025,
    "make": "BMW",
    "issueType": "r"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

print("Available BMW models for 2025:\n")

for item in data.get("results", []):
    print(item.get("model"))