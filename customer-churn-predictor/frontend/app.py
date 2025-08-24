import streamlit as st
import pandas as pd
import os

OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "predictions_log.csv")

st.set_page_config(page_title="Churn Prediction Dashboard", layout="centered")
st.title("📊 Customer Churn Prediction Dashboard")

st.subheader("Real-time Predictions Log")

if os.path.exists(OUTPUT_FILE):
    df = pd.read_csv(OUTPUT_FILE)
    st.dataframe(df)
else:
    st.write("No predictions yet. Run the data generator to create logs.")
