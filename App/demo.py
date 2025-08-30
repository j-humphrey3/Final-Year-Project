import requests

API_URL = "http://localhost:8000/classify"

print("=== Scam Classifier ===")
print("Enter a website URL to classify, or type 'exit' to quit.\n")

while True:
    url = input("Enter URL: ").strip()
    if not url.startswith("http"):
        url = "http://" + url

    try:
        response = requests.post(API_URL, json={"url": url})
        response.raise_for_status()
        result = response.json()
        print("\n--- Classification Result ---")
        print(f"URL:         {result['url']}")
        print(f"Image Score: {result['img_score']}")
        print(f"HTML Score:  {result['html_score']}")
        print(f"Final Score: {result['final_score']}")
        print(f"Prediction:  {result['label'].upper()}")
        print("-----------------------------\n")
    except Exception as e:
        print(f"Error: {e}\n")
