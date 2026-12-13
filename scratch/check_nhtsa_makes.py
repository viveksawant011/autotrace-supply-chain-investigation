import requests

url = "https://api.nhtsa.gov/products/vehicle/makes"

params = {
    "modelYear": 2025,
    "issueType": "r"
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

target_makes = [
    "BMW",
    "MERCEDES-BENZ",
    "VOLKSWAGEN",
    "AUDI",
    "PORSCHE"
]

available_makes = {
    item["make"] for item in data.get("results", [])
}

for make in target_makes:
    if make in available_makes:
        print("FOUND:", make)
    else:
        print("NOT FOUND:", make)