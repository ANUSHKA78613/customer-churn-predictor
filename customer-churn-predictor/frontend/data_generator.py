import time
import requests
import random
import pandas as pd
from datetime import datetime
import os

API_URL = "http://127.0.0.1:8000/predict"
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "predictions_log.csv")

def generate_customer():
    return {
        "customerID": f"CUST-{random.randint(1000,9999)}",
        "tenure": random.randint(1, 72),
        "monthly_charges": round(random.uniform(20, 120), 2),
        "total_charges": round(random.uniform(100, 8000), 2)
    }

def send_and_log(customer):
    try:
        response = requests.post(API_URL, json=customer, timeout=10)
        response.raise_for_status()
        result = response.json()
        
        customer["Churn"] = result.get("Churn", "Unknown")
        customer["Probability"] = result.get("Probability", 0.0)
        customer["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        df = pd.DataFrame([customer])
        df.to_csv(OUTPUT_FILE, mode="a", index=False, header=not os.path.exists(OUTPUT_FILE))
        print(f"Logged: {customer}")
    except Exception as e:
        print(f"API call failed: {e}")

if __name__ == "__main__":
    while True:
        cust = generate_customer()
        send_and_log(cust)
        time.sleep(3)
