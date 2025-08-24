import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

ROOT = os.path.dirname(os.path.dirname(__file__))  # backend/
DATA_PATH = os.path.join(ROOT, "data", "telco_customer_churn.csv")
MODEL_OUT = os.path.join(ROOT, "churn_model.pkl")
FEATURES_OUT = os.path.join(ROOT, "features.pkl")

def main():
    print("Loading data:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)

    # Convert TotalCharges to numeric and drop NaNs
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=["tenure", "MonthlyCharges", "TotalCharges", "Churn"])

    # Map target to 0/1
    df["ChurnFlag"] = df["Churn"].map({"No": 0, "Yes": 1})

    # Keep only numeric features
    df_small = df[["tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]].copy()

    # Rename columns
    df_small = df_small.rename(columns={
        "MonthlyCharges": "monthly_charges",
        "TotalCharges": "total_charges"
    })

    X = df_small[["tenure", "monthly_charges", "total_charges"]]
    y = df_small["ChurnFlag"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training RandomForest on 3 features...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Model accuracy on test set: {acc:.4f}")

    # Save model and feature list
    joblib.dump(model, MODEL_OUT)
    joblib.dump(list(X.columns), FEATURES_OUT)
    print(f"Saved model -> {MODEL_OUT}")
    print(f"Saved features -> {FEATURES_OUT}")

if __name__ == "__main__":
    main()
