import requests

url = "https://api.nhtsa.gov/recalls/recallsByVehicle"

params = {
    "make": "BMW",
    "model": "2 SERIES GRAN COUPE",
    "modelYear": 2025
}

response = requests.get(url, params=params, timeout=30)

print("Request URL:", response.url)
print("Status:", response.status_code)
print("Error response:", response.text)