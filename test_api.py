import requests

resp = requests.post(
    "http://127.0.0.1:8000/analyze",
    headers={"X-API-Key": "dev-local-key"},   # use the API_KEY from your .env, or this default if unset
    json={"ticker": "AAPL", "query": "Should I buy AAPL?"},
    stream=True
)

print(f"Status code: {resp.status_code}")
print("---")

for line in resp.iter_lines():
    if line:
        print(line.decode("utf-8"))

