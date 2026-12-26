
import json
import urllib.request
import urllib.error
import pandas as pd

# Load actual test dataset
data = pd.read_csv("data/processed/X_test.csv")

# Select one real record
row = data.iloc[0]

# Prepare request
payload = {
    "records": [
        {column: float(value) for column, value in row.items()}
    ]
}

url = "http://127.0.0.1:8000/predict"

request = urllib.request.Request(
    url,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))

    print("\n========== API TEST ==========")
    print("HTTP Status:", response.status)
    print("Input features:", len(row))
    print("Total records:", result["total_records"])
    print("\nPrediction:")
    print(json.dumps(result["predictions"][0], indent=4))
    print("\nAPI TEST SUCCESSFUL")

except urllib.error.HTTPError as error:
    print("HTTP Error:", error.code)
    print(error.read().decode("utf-8"))

except Exception as error:
    print("API Test Failed:", error)
