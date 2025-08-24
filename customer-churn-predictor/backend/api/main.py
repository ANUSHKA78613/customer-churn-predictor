from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI()

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(CURRENT_DIR, "..", "churn_model.pkl")
FEATURES_PATH = os.path.join(CURRENT_DIR, "..", "features.pkl")

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURES_PATH)

class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    customerID: str

@app.post("/predict")
def predict(customer: Customer):
    input_df = pd.DataFrame([{
        "tenure": customer.tenure,
        "monthly_charges": customer.monthly_charges,
        "total_charges": customer.total_charges
    }])
    
    # Ensure column order matches features
    input_df = input_df[features]

    pred_prob = model.predict_proba(input_df)[0][1]
    pred_label = "Churn" if pred_prob > 0.5 else "No"

    return {
        "customerID": customer.customerID,
        "Churn": pred_label,
        "Probability": round(pred_prob, 3)
    }
